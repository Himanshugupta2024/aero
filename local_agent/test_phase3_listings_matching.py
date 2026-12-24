"""Phase 3 failing-first tests: CDP listing extraction, role/skills/location/experience scoring & reasons."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.job_assistant import (
    extract_cdp_job_cards,
    filter_rank_and_dedupe_job_leads,
    inspect_cdp_job_listings,
    save_shortlist_report,
)
from local_agent.job_discovery import score_and_enrich_job


class TestPhase3ListingsAndMatching(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_extract_cdp_job_cards_preserves_url_company_location(self) -> None:
        fake_list = {
            "ok": True,
            "url": "https://www.linkedin.com/jobs/search/?keywords=AutoCAD&location=Mohali",
            "elements": [
                {
                    "id": 11,
                    "tag": "a",
                    "label": "AutoCAD Designer | Acme CAD | Mohali",
                    "href": "https://www.linkedin.com/jobs/view/123456/",
                },
                {
                    "id": 12,
                    "tag": "a",
                    "label": "Sign in",
                    "href": "https://www.linkedin.com/login",
                },
            ],
        }
        with mock.patch("local_agent.cdp_client.list_elements", return_value=fake_list):
            cards = extract_cdp_job_cards(url_hint="linkedin")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["title"], "AutoCAD Designer")
        self.assertEqual(cards[0]["company"], "Acme CAD")
        self.assertEqual(cards[0]["location"], "Mohali")
        self.assertEqual(cards[0]["url"], "https://www.linkedin.com/jobs/view/123456/")

    def test_02_inspect_cdp_job_listings_extracts_detail_fields_and_blocks_captcha(self) -> None:
        fake_list = {
            "ok": True,
            "url": "https://www.linkedin.com/jobs/search/?keywords=AutoCAD&location=Mohali",
            "elements": [
                {
                    "id": 21,
                    "tag": "a",
                    "label": "AutoCAD Draftsman | Punjab Design | Mohali",
                    "href": "https://www.linkedin.com/jobs/view/999001/",
                }
            ],
        }
        fake_page = {
            "ok": True,
            "text": "AutoCAD Draftsman at Punjab Design, Mohali. Experience: 0-1 years. Salary: Rs. 25,000/month. Required: AutoCAD, CAD.",
        }
        with (
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": fake_list["url"]}]),
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "captcha": False, "auth_wall": False}),
            mock.patch("local_agent.cdp_client.list_elements", return_value=fake_list),
            mock.patch("local_agent.cdp_client.navigate", return_value={"ok": True}),
            mock.patch("local_agent.cdp_client.read_page", return_value=fake_page),
        ):
            res = inspect_cdp_job_listings(url_hint="linkedin", inspect_details=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"], "LISTINGS_INSPECTED")
        item = res["inspected"][0]
        self.assertTrue(item.get("inspected"))
        self.assertIn("0-1", item.get("experience", "").lower())
        self.assertIn("25,000", item.get("salary", ""))

        # Detail page hitting CAPTCHA MUST return BLOCKED instead of bypassing!
        with (
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": fake_list["url"]}]),
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "captcha": False, "auth_wall": False}),
            mock.patch("local_agent.cdp_client.list_elements", return_value=fake_list),
            mock.patch("local_agent.cdp_client.navigate", return_value={"ok": True}),
            mock.patch("local_agent.cdp_client.read_page", return_value={"ok": True, "text": "Please solve reCAPTCHA to verify you are human"}),
        ):
            blk = inspect_cdp_job_listings(url_hint="linkedin", inspect_details=True)
        self.assertFalse(blk["ok"])
        self.assertEqual(blk["state"], "BLOCKED")
        self.assertEqual(blk["reason"], "captcha_detected")

    def test_03_scores_role_skills_location_experience_and_explains_shortlist(self) -> None:
        prof = {
            "city": "Mohali",
            "skills": "AutoCAD, CAD, Excel",
            "resume_verified_domains": "autocad",
            "years_exp": "0",
            "monthly_take_home_min_inr": "20000",
        }
        good_job = {
            "title": "AutoCAD Designer",
            "company": "Acme CAD",
            "location": "Mohali",
            "experience": "0-1 years",
            "salary": "Rs. 25,000/month",
            "description": "Looking for AutoCAD and CAD fresher in Mohali.",
            "source": "linkedin",
            "url": "https://www.linkedin.com/jobs/view/111",
        }
        senior_job = {
            "title": "AutoCAD Designer",
            "company": "Big Infra",
            "location": "Mohali",
            "experience": "6+ years",
            "salary": "Rs. 25,000/month",
            "description": "Senior AutoCAD role requiring 6+ years experience.",
            "source": "linkedin",
            "url": "https://www.linkedin.com/jobs/view/222",
        }
        r_good = score_and_enrich_job(good_job, profile=prof, target_role="AutoCAD")
        r_sen = score_and_enrich_job(senior_job, profile=prof, target_role="AutoCAD")
        for key in ("role", "skills", "location", "experience"):
            self.assertIn(key, r_good.get("score_breakdown", {}))
        self.assertGreater(r_good["match_score"], r_sen["match_score"])
        self.assertIn("autocad", r_good["recommendation_reason"].lower())
        self.assertIn("mohali", r_good["recommendation_reason"].lower())
        self.assertIn("experience", r_good["recommendation_reason"].lower())
        self.assertIn("experience", r_sen["recommendation_reason"].lower())

    def test_04_filter_rank_and_report_show_why_shortlisted(self) -> None:
        prof = {"city": "Mohali", "skills": "AutoCAD, CAD", "resume_verified_domains": "autocad", "years_exp": "0"}
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "Acme CAD",
                "location": "Mohali",
                "experience": "0-1 years",
                "description": "AutoCAD drafting in Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/1",
            },
            {
                "title": "Insurance Sales Executive",
                "company": "Foo",
                "location": "Mohali",
                "description": "Cold calling sales",
                "source": "naukri",
                "url": "https://www.naukri.com/job/2",
            },
        ]
        ranked, rejected = filter_rank_and_dedupe_job_leads(leads, role="AutoCAD", location="Mohali", profile=prof)
        self.assertEqual(rejected, 1)
        self.assertEqual(len(ranked), 1)
        self.assertTrue(ranked[0].get("recommendation_reason"))
        rep = save_shortlist_report(
            "AutoCAD",
            location="Mohali",
            search_urls=[{"platform": "linkedin", "role": "AutoCAD", "location": "Mohali", "url": "https://www.linkedin.com/jobs/search/?keywords=AutoCAD&location=Mohali"}],
            listings=ranked,
            out_dir=self.tmp_dir,
            allowed_roots=[self.tmp_dir],
        )
        self.assertTrue(rep["ok"])
        md = Path(rep["path"]).read_text(encoding="utf-8")
        self.assertIn("Why shortlisted:", md)
        self.assertIn("Score:", md)


if __name__ == "__main__":
    unittest.main()
