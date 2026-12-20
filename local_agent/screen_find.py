"""Zero-VRAM local screen target finder using Windows UI Automation and WinRT OCR."""

from __future__ import annotations

import atexit
import base64
import ctypes
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass

_UI_NOUN_SUFFIX_RE = re.compile(
    r"\s+(?:button|btn|icon|tab|link|box|field|menu|option|checkbox|switch|toggle)$",
    re.I,
)
_PUNCT_RE = re.compile(r"[^\w\s&+%-]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ScreenBox:
    text: str
    x: int
    y: int
    w: int
    h: int
    line_id: int = 0

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


def _norm(text: str) -> str:
    s = _PUNCT_RE.sub(" ", (text or "").lower())
    return _WS_RE.sub(" ", s).strip()


def strip_ui_filler(query: str) -> str:
    """Remove leading articles and trailing UI noun hints like 'button' or 'icon'."""
    q = _WS_RE.sub(" ", (query or "").strip())
    q = re.sub(r"^(?:the|a|an)\s+", "", q, flags=re.I)
    stripped = _UI_NOUN_SUFFIX_RE.sub("", q).strip()
    return stripped or q


def score_label_match(query: str, candidate: str) -> float:
    """Return match confidence in [0.0, 1.0] for matching UI/OCR text against query."""
    q_raw = _norm(query)
    q_core = _norm(strip_ui_filler(query))
    c = _norm(candidate)
    if not q_core or not c:
        return 0.0
    if q_raw and c == q_raw:
        return 1.0
    if c == q_core:
        return 0.94
    ratio = min(1.0, len(q_core) / max(1, len(c)))
    too_long = len(c) > max(72, len(q_core) * 6)
    for q in (q_raw, q_core):
        if not q:
            continue
        if len(q) <= 2 and c != q:
            # Avoid accidental 1-2 char substring hits on unrelated UI words.
            continue
        if c.startswith(q + " ") or c.endswith(" " + q):
            if too_long and not c.startswith(q + " "):
                continue
            return 0.86 + 0.04 * ratio
        if too_long:
            continue
        if re.search(rf"\b{re.escape(q)}\b", c):
            return 0.80 + 0.04 * ratio
        if len(q) >= 4 and q in c:
            return 0.62 + 0.04 * ratio
    return 0.0


def match_ocr_words(query: str, words: list[ScreenBox]) -> tuple[int, int, str, float] | None:
    """Find best matching single word or contiguous same-line word span."""
    if not words:
        return None
    by_line: dict[int, list[ScreenBox]] = {}
    for w in words:
        by_line.setdefault(w.line_id, []).append(w)

    q_words = len(_norm(strip_ui_filler(query)).split())
    max_span = max(1, min(6, q_words + 2))
    best: tuple[float, int, int, int, str] | None = None  # score, -span_area, x, y, text

    for line_boxes in by_line.values():
        n = len(line_boxes)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_span) + 1):
                span = line_boxes[i:j]
                phrase = " ".join(b.text for b in span)
                sc = score_label_match(query, phrase)
                if sc <= 0.0:
                    continue
                x1 = min(b.x for b in span)
                y1 = min(b.y for b in span)
                x2 = max(b.x + b.w for b in span)
                y2 = max(b.y + b.h for b in span)
                area = max(1, (x2 - x1) * (y2 - y1))
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cand = (sc, -area, cx, cy, phrase)
                if best is None or cand > best:
                    best = cand

    if best is None:
        return None
    return best[2], best[3], best[4], best[0]


_END_SENTINEL = "__FF_END__"

_PS_WARM_PREAMBLE = r"""
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -TypeDefinition '
using System;
using System.Runtime.InteropServices;
public static class FfDpi {
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr FindWindow(string cls, string name);
}
' | Out-Null
[FfDpi]::SetProcessDPIAware() | Out-Null
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
$script:FfAsTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*'
})[0]
$script:FfOcrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
function FfAwait($WinRtTask, $ResultType) {
    $netTask = $script:FfAsTask.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
function FfGetRoots([Int64]$fg) {
    $roots = @()
    $seen = @{}
    # Prefer visible #32770 modal dialogs first so Save/Confirm/Cancel popups win over parent windows.
    try {
        $dlgCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ClassNameProperty, '#32770')
        $dlgs = [System.Windows.Automation.AutomationElement]::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children, $dlgCond)
        for ($di = 0; $di -lt [Math]::Min(8, $dlgs.Count); $di++) {
            $d = $dlgs.Item($di)
            if ($null -eq $d -or $d.Current.IsOffscreen) { continue }
            $dh = [Int64]$d.Current.NativeWindowHandle
            if ($dh -gt 0 -and -not $seen.ContainsKey($dh)) {
                $seen[$dh] = $true
                $roots += $d
            }
        }
    } catch {}
    if ($fg -gt 0 -and -not $seen.ContainsKey($fg)) {
        $fgEl = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]::new($fg))
        if ($null -ne $fgEl) {
            $seen[$fg] = $true
            $roots += $fgEl
        }
    }
    $tb = [FfDpi]::FindWindow('Shell_TrayWnd', $null)
    if ($tb -ne [IntPtr]::Zero) {
        $tbh = [Int64]$tb.ToInt64()
        if (-not $seen.ContainsKey($tbh)) {
            $seen[$tbh] = $true
            $roots += [System.Windows.Automation.AutomationElement]::FromHandle($tb)
        }
    }
    return ,$roots
}
function FfAct($el, [string]$action, [string]$val) {
    if ($null -eq $el -or $el.Current.IsPassword) { return "FAIL|blocked" }
    $sp = $null
    if ($el.TryGetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern, [ref]$sp)) {
        try { $sp.ScrollIntoView() } catch {}
    }
    if ($action -eq "value") {
        $vp = $null
        if ($el.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp) -and -not $vp.Current.IsReadOnly) {
            try { $el.SetFocus() } catch {}
            $vp.SetValue($val)
            return "OK|ValuePattern"
        }
        return "FAIL|no_value_pattern"
    }
    $p = $null
    if ($el.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$p)) {
        $p.Invoke(); return "OK|InvokePattern"
    }
    if ($el.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$p)) {
        $p.Toggle(); return "OK|TogglePattern"
    }
    if ($el.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$p)) {
        $p.Select(); return "OK|SelectionItemPattern"
    }
    if ($el.TryGetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern, [ref]$p)) {
        if ($p.Current.ExpandCollapseState -eq [System.Windows.Automation.ExpandCollapseState]::Collapsed) { $p.Expand() } else { $p.Collapse() }
        return "OK|ExpandCollapsePattern"
    }
    return "FAIL|no_invoke_pattern"
}
function FfNorm([string]$s) {
    if ([string]::IsNullOrWhiteSpace($s)) { return "" }
    $t = [regex]::Replace($s.ToLowerInvariant(), '[^\w\s&+%-]+', ' ')
    return ([regex]::Replace($t, '\s+', ' ')).Trim()
}
function FfScore([string]$qRaw, [string]$qCore, [string]$cand) {
    $c = FfNorm $cand
    if (-not $qCore -or -not $c) { return 0.0 }
    if ($qRaw -and $c -eq $qRaw) { return 1.0 }
    if ($c -eq $qCore) { return 0.94 }
    $ratio = [Math]::Min(1.0, ([double]$qCore.Length / [Math]::Max(1, $c.Length)))
    $tooLong = $c.Length -gt [Math]::Max(72, $qCore.Length * 6)
    foreach ($q in @($qRaw, $qCore)) {
        if (-not $q) { continue }
        if ($q.Length -le 2 -and $c -ne $q) { continue }
        if ($c.StartsWith($q + ' ') -or $c.EndsWith(' ' + $q)) {
            if ($tooLong -and -not $c.StartsWith($q + ' ')) { continue }
            return (0.86 + 0.04 * $ratio)
        }
        if ($tooLong) { continue }
        if ([regex]::IsMatch($c, '\b' + [regex]::Escape($q) + '\b')) {
            return (0.80 + 0.04 * $ratio)
        }
        if ($q.Length -ge 4 -and $c.Contains($q)) {
            return (0.62 + 0.04 * $ratio)
        }
    }
    return 0.0
}
while ($true) {
    $b64 = [Console]::In.ReadLine()
    if ($null -eq $b64) { break }
    $b64 = $b64.Trim()
    if (-not $b64) { continue }
    try {
        $req = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64)) | ConvertFrom-Json
        if ($req.op -eq "uia_find") {
            $cond = [System.Windows.Automation.Condition]::TrueCondition
            $roots = FfGetRoots ([Int64]$req.fg)
            for ($ri = 0; $ri -lt $roots.Count; $ri++) {
                $root = $roots[$ri]
                if ($null -eq $root) { continue }
                $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                $lim = [Math]::Min(1200, $els.Count)
                for ($i = 0; $i -lt $lim; $i++) {
                    $c = $els.Item($i).Current
                    if ($c.IsOffscreen -or $c.IsPassword -or [string]::IsNullOrWhiteSpace($c.Name)) { continue }
                    $r = $c.BoundingRectangle
                    if ($r.Width -lt 4 -or $r.Height -lt 4 -or [double]::IsInfinity($r.Width) -or [double]::IsInfinity($r.X)) { continue }
                    $cx = [int]($r.X + $r.Width / 2)
                    $cy = [int]($r.Y + $r.Height / 2)
                    $cleanName = $c.Name -replace "[\r\n\t|]+", " "
                    $ct = ($c.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    Write-Output ("$ri|$i|$cx|$cy|" + [int]$r.Width + "|" + [int]$r.Height + "|$ct|$cleanName")
                }
            }
        } elseif ($req.op -eq "uia_find_and_act") {
            $cond = [System.Windows.Automation.Condition]::TrueCondition
            $roots = FfGetRoots ([Int64]$req.fg)
            $qRaw = FfNorm ([string]$req.query_raw)
            $qCore = FfNorm ([string]$req.query_core)
            $prefer = @()
            if ($null -ne $req.prefer_types) { $prefer = @($req.prefer_types) }
            $bestEl = $null
            $bestScore = 0.0
            $bestArea = [Int64]::MaxValue
            $bestCx = 0
            $bestCy = 0
            $bestName = ""
            for ($ri = 0; $ri -lt $roots.Count; $ri++) {
                $root = $roots[$ri]
                if ($null -eq $root) { continue }
                $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                $lim = [Math]::Min(1200, $els.Count)
                for ($i = 0; $i -lt $lim; $i++) {
                    $el = $els.Item($i)
                    $c = $el.Current
                    if ($c.IsOffscreen -or $c.IsPassword -or [string]::IsNullOrWhiteSpace($c.Name)) { continue }
                    $r = $c.BoundingRectangle
                    if ($r.Width -lt 4 -or $r.Height -lt 4 -or [double]::IsInfinity($r.Width) -or [double]::IsInfinity($r.X)) { continue }
                    $sc = FfScore $qRaw $qCore $c.Name
                    if ($sc -le 0.0) { continue }
                    $ct = ($c.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    if ($prefer -contains $ct) { $sc += 0.05 }
                    $area = [Int64][Math]::Max(1, [int]$r.Width * [int]$r.Height)
                    if (($sc -gt $bestScore) -or (($sc -eq $bestScore) -and ($area -lt $bestArea))) {
                        $bestScore = $sc
                        $bestArea = $area
                        $bestEl = $el
                        $bestCx = [int]($r.X + $r.Width / 2)
                        $bestCy = [int]($r.Y + $r.Height / 2)
                        $bestName = ($c.Name -replace "[\r\n\t|]+", " ").Trim()
                    }
                }
            }
            if ($null -eq $bestEl) {
                Write-Output "MISS"
            } else {
                $actRes = FfAct $bestEl ([string]$req.action) ([string]$req.value)
                Write-Output ("$actRes|$bestCx|$bestCy|$bestName")
            }
        } elseif ($req.op -eq "uia_act") {
            $cond = [System.Windows.Automation.Condition]::TrueCondition
            $roots = FfGetRoots ([Int64]$req.fg)
            $ri = [int]$req.ri
            $idx = [int]$req.idx
            if ($ri -ge 0 -and $ri -lt $roots.Count -and $null -ne $roots[$ri]) {
                $els = $roots[$ri].FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                if ($idx -ge 0 -and $idx -lt $els.Count) {
                    Write-Output (FfAct $els.Item($idx) ([string]$req.action) ([string]$req.value))
                } else { Write-Output "FAIL|stale_idx" }
            } else { Write-Output "FAIL|no_root" }
        } elseif ($req.op -eq "uia_hwnd_dump") {
            $cond = [System.Windows.Automation.Condition]::TrueCondition
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -ne $root) {
                $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                $lim = [Math]::Min(1800, $els.Count)
                for ($i = 0; $i -lt $lim; $i++) {
                    $c = $els.Item($i).Current
                    if ($c.IsOffscreen -or $c.IsPassword -or [string]::IsNullOrWhiteSpace($c.Name)) { continue }
                    $r = $c.BoundingRectangle
                    if ($r.Width -lt 2 -or $r.Height -lt 2 -or [double]::IsInfinity($r.Width) -or [double]::IsInfinity($r.X)) { continue }
                    $cleanName = $c.Name -replace "[\r\n\t|]+", " "
                    $ct = ($c.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    Write-Output ("" + [int]$r.X + "|" + [int]$r.Y + "|" + [int]$r.Width + "|" + [int]$r.Height + "|$ct|$cleanName")
                }
            }
        } elseif ($req.op -eq "uia_ide_chat_probe") {
            $cond = [System.Windows.Automation.Condition]::TrueCondition
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output '{"ok":false,"error":"root_null"}'
            } else {
                $maxNodes = if ($req.max_nodes) { [int]$req.max_nodes } else { 2500 }
                $maxChars = if ($req.max_chars) { [int]$req.max_chars } else { 32000 }
                $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                $lim = [Math]::Min($maxNodes, $els.Count)
                $hasInput = $false
                $inputDisabled = $false
                $hasStop = $false
                $hasQueued = $false
                $approvalBtns = New-Object System.Collections.Generic.List[string]
                $respActionIndices = New-Object System.Collections.Generic.List[int]
                $userTurnIndices = New-Object System.Collections.Generic.List[int]
                $lastCopyIdx = -1
                $copyCodeCount = 0
                $allTextParts = New-Object System.Collections.Generic.List[object]
                $fallbackDoc = ""
                for ($i = 0; $i -lt $lim; $i++) {
                    try {
                        $el = $els.Item($i)
                        $c = $el.Current
                        if ($c.IsPassword) { continue }
                        $ct = ($c.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                        $nm = [string]$c.Name
                        $aid = [string]$c.AutomationId
                        $low = $nm.Trim().ToLower()
                        if ($aid -eq "antigravity.agentSidePanelInputBox" -or (($ct -eq "ComboBox" -or $ct -eq "Edit") -and $low -eq "message input")) {
                            $hasInput = $true
                            if (-not $c.IsEnabled) {
                                $inputDisabled = $true
                            }
                        }
                        if ($ct -eq "Document" -and $aid -eq "RootWebArea" -and -not $fallbackDoc) {
                            try {
                                $tp = $el.GetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern)
                                if ($null -ne $tp) {
                                    $rawDoc = [string]$tp.DocumentRange.GetText($maxChars + 200)
                                    if ($rawDoc) { $fallbackDoc = $rawDoc }
                                }
                            } catch {}
                        }
                        if ($ct -eq "Group" -and $low -eq "response actions") {
                            $respActionIndices.Add($i)
                        } elseif ($ct -eq "Group" -and $low -eq "expand message") {
                            $userTurnIndices.Add($i)
                        } elseif ($ct -eq "Button" -and $low -eq "undo to this point") {
                            $userTurnIndices.Add($i)
                        } elseif ($ct -eq "Group" -and $low -eq "queued messages") {
                            $hasQueued = $true
                        }
                        if ($ct -eq "Button" -and $c.IsEnabled) {
                            if ($low -match "^(stop|stop generating|cancel|abort)$") {
                                $hasStop = $true
                            } elseif ($low -eq "collapse queued messages") {
                                $hasQueued = $true
                            } elseif ($low -match "^(copy code|copy command)$") {
                                $copyCodeCount++
                            } elseif ($low -eq "copy" -and $respActionIndices.Count -gt 0) {
                                # Track 'Copy' buttons strictly inside the latest Response actions group (within small tree offset).
                                $lastRa = $respActionIndices[$respActionIndices.Count - 1]
                                if ($i -gt $lastRa -and ($i - $lastRa) -le 12) {
                                    $lastCopyIdx = $i
                                }
                            } elseif ($low -match "^(approve|allow|allow once|always allow|proceed|accept|accept all|run|run command|yes, run|confirm|reject|deny|delete file)$") {
                                $approvalBtns.Add($nm.Trim())
                            }
                        }
                        if ($ct -in @("Text", "ListItem") -and -not [string]::IsNullOrWhiteSpace($nm)) {
                            $allTextParts.Add([pscustomobject]@{ idx = $i; text = $nm; ct = $ct })
                        }
                    } catch {}
                }
                # Determine bounded slice for the latest assistant turn.
                $endIdx = $lim
                $startIdx = 0
                $bounded = $false
                if ($respActionIndices.Count -gt 0) {
                    $endIdx = $respActionIndices[$respActionIndices.Count - 1]
                    $prevRa = if ($respActionIndices.Count -ge 2) { $respActionIndices[$respActionIndices.Count - 2] } else { -1 }
                    $prevUser = -1
                    foreach ($ui in $userTurnIndices) {
                        if ($ui -lt $endIdx -and $ui -gt $prevUser) { $prevUser = $ui }
                    }
                    $startIdx = [Math]::Max($prevRa, $prevUser) + 1
                    $bounded = $true
                }
                $sb = New-Object System.Text.StringBuilder
                $turnCopyCode = 0
                if ($bounded) {
                    for ($k = $startIdx; $k -lt $endIdx -and $k -lt $lim; $k++) {
                        try {
                            $ek = $els.Item($k).Current
                            if ($ek.IsPassword) { continue }
                            $ctk = ($ek.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                            $nmk = [string]$ek.Name
                            if ($ctk -eq "Button" -and $nmk.Trim().ToLower() -match "^(copy code|copy command)$") {
                                $turnCopyCode++
                            }
                        } catch {}
                    }
                    foreach ($pt in $allTextParts) {
                        if ($pt.idx -ge $startIdx -and $pt.idx -lt $endIdx) {
                            # Skip redundant ListItem wrapper when child Text nodes exist by preferring Text nodes.
                            if ($pt.ct -eq "Text") {
                                if ($sb.Length -gt 0) { [void]$sb.Append("`n") }
                                [void]$sb.Append($pt.text)
                                if ($sb.Length -gt $maxChars) { break }
                            }
                        }
                    }
                }
                $respText = $sb.ToString().Trim()
                $truncated = $false
                $usedFallback = $false
                if (-not $respText -and $fallbackDoc) {
                    $respText = $fallbackDoc.Trim()
                    $usedFallback = $true
                }
                if (-not $respText -and $allTextParts.Count -gt 0) {
                    $sb2 = New-Object System.Text.StringBuilder
                    foreach ($pt in $allTextParts) {
                        if ($pt.ct -eq "Text") {
                            if ($sb2.Length -gt 0) { [void]$sb2.Append("`n") }
                            [void]$sb2.Append($pt.text)
                            if ($sb2.Length -gt $maxChars) { break }
                        }
                    }
                    $respText = $sb2.ToString().Trim()
                    $usedFallback = $true
                }
                if ($respText.Length -gt $maxChars) {
                    $respText = $respText.Substring(0, $maxChars)
                    $truncated = $true
                }
                $payload = [ordered]@{
                    ok = $true
                    node_count = $els.Count
                    has_input_box = $hasInput
                    input_disabled = $inputDisabled
                    has_stop_cue = $hasStop
                    has_queued_cue = $hasQueued
                    approval_buttons = @($approvalBtns)
                    response_actions_count = $respActionIndices.Count
                    user_turn_count = $userTurnIndices.Count
                    last_copy_index = $lastCopyIdx
                    copy_code_count = if ($bounded) { $turnCopyCode } else { $copyCodeCount }
                    bounded_turn = $bounded
                    used_fallback = $usedFallback
                    truncated = $truncated
                    text = $respText
                }
                Write-Output ($payload | ConvertTo-Json -Compress -Depth 4)
            }
        } elseif ($req.op -eq "uia_ide_invoke_copy") {
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output "FAIL|root_null"
            } else {
                $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
                $targetIdx = [int]$req.copy_index
                if ($targetIdx -lt 0 -or $targetIdx -ge $els.Count) {
                    Write-Output "FAIL|stale_idx"
                } else {
                    $btn = $els.Item($targetIdx)
                    $bc = $btn.Current
                    $bct = ($bc.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    if ($bct -ne "Button" -or $bc.Name.Trim().ToLower() -ne "copy" -or -not $bc.IsEnabled) {
                        Write-Output "FAIL|not_copy_button"
                    } else {
                        # Re-verify a Response actions group immediately precedes this Copy button.
                        $verified = $false
                        for ($j = $targetIdx - 1; $j -ge [Math]::Max(0, $targetIdx - 12); $j--) {
                            $jc = $els.Item($j).Current
                            $jct = ($jc.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                            if ($jct -eq "Group" -and $jc.Name.Trim().ToLower() -eq "response actions") {
                                $verified = $true
                                break
                            }
                        }
                        if (-not $verified) {
                            Write-Output "FAIL|copy_outside_response_actions"
                        } else {
                            $inv = $btn.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
                            if ($null -ne $inv) {
                                $inv.Invoke()
                                Write-Output "OK|invoked"
                            } else {
                                Write-Output "FAIL|no_invoke_pattern"
                            }
                        }
                    }
                }
            }
        } elseif ($req.op -eq "ocr") {
            if ($null -ne $script:FfOcrEngine -and (Test-Path $req.path)) {
                $file = FfAwait ([Windows.Storage.StorageFile]::GetFileFromPathAsync([string]$req.path)) ([Windows.Storage.StorageFile])
                $stream = FfAwait ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
                try {
                    $decoder = FfAwait ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
                    $bitmap = FfAwait ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
                    $ocr = FfAwait ($script:FfOcrEngine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                    $li = 0
                    foreach ($line in $ocr.Lines) {
                        foreach ($w in $line.Words) {
                            $r = $w.BoundingRect
                            $t = $w.Text -replace "[\r\n\t|]+", " "
                            Write-Output ("$li|" + [int]$r.X + "|" + [int]$r.Y + "|" + [int]$r.Width + "|" + [int]$r.Height + "|" + $t)
                        }
                        $li++
                    }
                } finally { $stream.Dispose() }
            }
        }
    } catch {
        Write-Output ("ERR|" + $_.Exception.Message)
    } finally {
        Write-Output "__FF_END__"
    }
}
"""


class _PsBridge:
    """Lazy warm PowerShell STA worker avoiding 900ms CLR cold-start per UIA/OCR query."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._out_q: queue.Queue[str | None] = queue.Queue()
        self._script_path: str | None = None
        atexit.register(self.close)

    def _ensure_script_path_locked(self) -> str:
        p = self._script_path
        if p and os.path.exists(p):
            return p
        fd, path = tempfile.mkstemp(prefix="aero_uia_bridge_", suffix=".ps1")
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="\n") as fh:
                fh.write(_PS_WARM_PREAMBLE)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        self._script_path = path
        return path

    def _start_locked(self) -> None:
        self.close_locked()
        script_path = self._ensure_script_path_locked()
        self._out_q = queue.Queue()
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        proc = self._proc
        q = self._out_q

        def _pump() -> None:
            try:
                if proc.stdout is not None:
                    for line in proc.stdout:
                        q.put(line.rstrip("\r\n"))
            finally:
                q.put(None)

        threading.Thread(target=_pump, name="aero-uia-ps", daemon=True).start()

    def close_locked(self) -> None:
        p = self._proc
        self._proc = None
        if p is not None:
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                from aero_core.safety.procs import kill_tree

                kill_tree(p.pid, grace_s=0.2)
                p.wait(timeout=0.5)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=0.5)
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self.close_locked()
            p = self._script_path
            self._script_path = None
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def request(self, payload: dict, *, timeout_s: float = 4.5, killswitch: object = None) -> list[str]:
        with self._lock:
            if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                return []
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                self._start_locked()
            proc = self._proc
            if proc is None or proc.stdin is None:
                return []
            while not self._out_q.empty():
                try:
                    self._out_q.get_nowait()
                except queue.Empty:
                    break
            raw_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
            try:
                proc.stdin.write(raw_b64 + "\n")
                proc.stdin.flush()
            except Exception:
                self.close_locked()
                return []

            lines: list[str] = []
            t_end = time.monotonic() + timeout_s
            while time.monotonic() < t_end:
                if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                    self.close_locked()
                    return []
                rem = max(0.05, t_end - time.monotonic())
                slice_s = min(0.25, rem) if killswitch is not None else rem
                try:
                    line = self._out_q.get(timeout=slice_s)
                except queue.Empty:
                    if killswitch is not None and time.monotonic() < t_end:
                        continue
                    self.close_locked()
                    return []
                if line is None:
                    self.close_locked()
                    return lines
                if line == _END_SENTINEL:
                    return lines
                lines.append(line)
            self.close_locked()
            return []


_PS_BRIDGE = _PsBridge()


_INVOKE_TYPES = frozenset({"Button", "MenuItem", "TabItem", "Hyperlink", "CheckBox", "RadioButton", "SplitButton", "ListItem"})
_VALUE_TYPES = frozenset({"Edit", "ComboBox", "Document"})


def _best_uia_candidate(query: str, lines: list[str], *, prefer_action: str = "invoke") -> tuple[float, int, int, int, str, int, int] | None:
    best: tuple[float, int, int, int, str, int, int] | None = None
    preferred = _VALUE_TYPES if prefer_action == "value" else _INVOKE_TYPES
    for line in lines:
        parts = line.split("|", 7)
        if len(parts) != 8:
            continue
        try:
            ri, idx, cx, cy, w, h = (
                int(parts[0]),
                int(parts[1]),
                int(parts[2]),
                int(parts[3]),
                int(parts[4]),
                int(parts[5]),
            )
        except ValueError:
            continue
        ct = parts[6].strip()
        name = parts[7].strip()
        sc = score_label_match(query, name)
        if sc <= 0.0:
            continue
        if ct in preferred:
            sc += 0.05
        area = max(1, w * h)
        cand = (sc, -area, cx, cy, name, ri, idx)
        if best is None or cand > best:
            best = cand
    return best


def find_via_uia(query: str, *, timeout_s: float = 3.5) -> tuple[int, int, str] | None:
    """Locate a UI element in the foreground window or taskbar via warm Windows UIA."""
    fg = int(ctypes.windll.user32.GetForegroundWindow())
    if not fg:
        return None
    lines = _PS_BRIDGE.request({"op": "uia_find", "fg": fg}, timeout_s=timeout_s)
    best = _best_uia_candidate(query, lines)
    if best is None:
        return None
    return best[2], best[3], f"uia:{best[4]}"


def uia_find_and_act(
    query: str,
    *,
    action: str = "invoke",
    value: str = "",
    timeout_s: float = 3.5,
) -> tuple[bool, int, int, str] | None:
    """Single-pass warm UIA scan (#32770 modal dialogs + fg + taskbar) and native action with ScrollItemPattern."""
    fg = int(ctypes.windll.user32.GetForegroundWindow())
    if not fg:
        return None
    prefer = sorted(_VALUE_TYPES if action == "value" else _INVOKE_TYPES)
    lines = _PS_BRIDGE.request(
        {
            "op": "uia_find_and_act",
            "fg": fg,
            "query_raw": query,
            "query_core": strip_ui_filler(query),
            "prefer_types": prefer,
            "action": action,
            "value": value,
        },
        timeout_s=timeout_s,
    )
    if not lines:
        return None
    status = lines[0].strip()
    if not status or status == "MISS":
        return None
    parts = status.split("|", 4)
    if len(parts) < 5:
        return None
    ok = parts[0] == "OK"
    pat = parts[1].strip()
    try:
        cx, cy = int(parts[2]), int(parts[3])
    except ValueError:
        return None
    name = parts[4].strip()
    return ok, cx, cy, f"{name} ({pat})"


def uia_act(
    query: str,
    *,
    action: str = "invoke",
    value: str = "",
    timeout_s: float = 3.5,
) -> tuple[bool, int, int, str] | None:
    """Find element via single-pass warm UIA and run native Invoke/Toggle/Select/ScrollIntoView or ValuePattern."""
    return uia_find_and_act(query, action=action, value=value, timeout_s=timeout_s)


def get_foreground_rect() -> tuple[int, int, int, int] | None:
    """Return active foreground window rect (left, top, width, height) or None if unavailable."""
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        w = int(r.right - r.left)
        h = int(r.bottom - r.top)
        if w < 16 or h < 16:
            return None
        return int(r.left), int(r.top), w, h
    except Exception:
        return None


def capture_screen_frame():
    """Capture one RGB PIL.Image of the primary monitor with mss: returns (img, off_x, off_y) or None."""
    try:
        import mss
        from PIL import Image
    except Exception:
        return None
    try:
        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            return img, int(mon.get("left", 0)), int(mon.get("top", 0))
    except Exception:
        return None


def crop_gray_roi(img, rect: tuple[int, int, int, int] | None, *, off_x: int = 0, off_y: int = 0):
    """Return grayscale PIL crop for active window ROI from an already-captured full-screen image."""
    if img is None:
        return None
    try:
        if rect is None:
            return img.convert("L")
        rx, ry, rw, rh = rect
        x1 = max(0, min(img.width - 1, int(rx) - int(off_x)))
        y1 = max(0, min(img.height - 1, int(ry) - int(off_y)))
        x2 = max(x1 + 1, min(img.width, int(rx) - int(off_x) + max(8, int(rw))))
        y2 = max(y1 + 1, min(img.height, int(ry) - int(off_y) + max(8, int(rh))))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return img.convert("L")
        return img.crop((x1, y1, x2, y2)).convert("L")
    except Exception:
        return None


def encode_png_from_image(img, *, max_width: int = 960) -> bytes | None:
    """Downscale and encode an already-captured PIL.Image as PNG bytes."""
    import io

    if img is None:
        return None
    try:
        out = img
        if max_width > 0 and out.width > max_width:
            nh = max(1, int(out.height * (max_width / out.width)))
            out = out.resize((max_width, nh))
        buf = io.BytesIO()
        out.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def _ocr_boxes_from_image(img, *, off_x: int = 0, off_y: int = 0, timeout_s: float = 4.5) -> list[ScreenBox]:
    if img is None:
        return []
    fd, tmp_path = tempfile.mkstemp(prefix="ff_ocr_", suffix=".png")
    os.close(fd)
    try:
        img.save(tmp_path, format="PNG")
        lines = _PS_BRIDGE.request({"op": "ocr", "path": tmp_path}, timeout_s=timeout_s)
    except Exception:
        return []
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    boxes: list[ScreenBox] = []
    for line in lines:
        parts = line.split("|", 5)
        if len(parts) != 6:
            continue
        try:
            li, x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        except ValueError:
            continue
        txt = parts[5].strip()
        if txt and w > 0 and h > 0:
            boxes.append(ScreenBox(text=txt, x=off_x + x, y=off_y + y, w=w, h=h, line_id=li))
    return boxes


def read_text_from_image(img, *, off_x: int = 0, off_y: int = 0, max_chars: int = 3200, timeout_s: float = 4.5) -> str:
    """Run WinRT OCR on an already-captured PIL.Image without a second mss grab."""
    boxes = _ocr_boxes_from_image(img, off_x=off_x, off_y=off_y, timeout_s=timeout_s)
    if not boxes:
        return ""
    by_line: dict[int, list[str]] = {}
    for b in sorted(boxes, key=lambda item: (item.line_id, item.x)):
        by_line.setdefault(b.line_id, []).append(b.text)
    lines = [" ".join(words) for _, words in sorted(by_line.items()) if words]
    joined = "\n".join(lines).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "..."
    return joined


def frame_mad(rect: tuple[int, int, int, int] | None = None):
    """Capture a lightweight grayscale frame for 0-VRAM visual diff verification."""
    try:
        import mss
        from PIL import Image
    except Exception:
        return None
    try:
        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            if rect is None:
                region = mon
            else:
                ox, oy = int(mon.get("left", 0)), int(mon.get("top", 0))
                mw, mh = int(mon.get("width", 1920)), int(mon.get("height", 1080))
                rx, ry, rw, rh = rect
                x1 = max(ox, min(ox + mw - 1, int(rx)))
                y1 = max(oy, min(oy + mh - 1, int(ry)))
                x2 = max(x1 + 1, min(ox + mw, int(rx) + max(8, int(rw))))
                y2 = max(y1 + 1, min(oy + mh, int(ry) + max(8, int(rh))))
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    region = mon
                else:
                    region = {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}
            raw = sct.grab(region)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX").convert("L")
    except Exception:
        return None


def mean_abs_diff(img_a, img_b) -> float:
    """Compute pixel mean absolute difference [0..255] between two grayscale frames."""
    if img_a is None or img_b is None or img_a.size != img_b.size:
        return 0.0
    from PIL import ImageChops, ImageStat

    diff = ImageChops.difference(img_a, img_b)
    return float(ImageStat.Stat(diff).mean[0])


def _ocr_screen_boxes(*, timeout_s: float = 4.5) -> list[ScreenBox]:
    """Capture screen via mss and extract OCR word boxes via warm WinRT OCR."""
    try:
        import mss
        from PIL import Image
    except Exception:
        return []

    fd, tmp_path = tempfile.mkstemp(prefix="ff_ocr_", suffix=".png")
    os.close(fd)
    try:
        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            img.save(tmp_path, format="PNG")
            off_x = int(mon.get("left", 0))
            off_y = int(mon.get("top", 0))

        lines = _PS_BRIDGE.request({"op": "ocr", "path": tmp_path}, timeout_s=timeout_s)
    except Exception:
        return []
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    boxes: list[ScreenBox] = []
    for line in lines:
        parts = line.split("|", 5)
        if len(parts) != 6:
            continue
        try:
            li, x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        except ValueError:
            continue
        txt = parts[5].strip()
        if txt and w > 0 and h > 0:
            boxes.append(ScreenBox(text=txt, x=off_x + x, y=off_y + y, w=w, h=h, line_id=li))
    return boxes


def find_via_ocr(query: str, *, timeout_s: float = 4.5) -> tuple[int, int, str] | None:
    """Capture screen via mss and match on-screen words via warm WinRT Windows.Media.Ocr."""
    boxes = _ocr_screen_boxes(timeout_s=timeout_s)
    if not boxes:
        return None
    matched = match_ocr_words(query, boxes)
    if matched is None:
        return None
    return matched[0], matched[1], f"ocr:{matched[2]}"


def get_foreground_title() -> str:
    """Return active foreground window title cleanly (excluding Aero overlays)."""
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        title = buf.value.strip()
        return "" if title in {"AeroOverlay", "AeroPointer"} else title
    except Exception:
        return ""


def get_screen_context(*, max_labels: int = 14, timeout_s: float = 1.2) -> tuple[str, list[str]]:
    """Return (foreground_title, concise_uia_labels) using 0-VRAM UIA discovery."""
    fg_title = get_foreground_title()
    try:
        fg = int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        fg = 0
    if not fg:
        return fg_title, []
    lines = _PS_BRIDGE.request({"op": "uia_find", "fg": fg}, timeout_s=timeout_s)
    interactive = _INVOKE_TYPES | _VALUE_TYPES
    seen: set[str] = set()
    labels: list[str] = []
    # Pass 1: interactive controls first; Pass 2: other short visible labels
    for only_interactive in (True, False):
        for line in lines:
            parts = line.split("|", 7)
            if len(parts) != 8:
                continue
            ct = parts[6].strip()
            name = _WS_RE.sub(" ", parts[7]).strip()
            if not name or len(name) > 48:
                continue
            if only_interactive and ct not in interactive:
                continue
            low = name.lower()
            if low in seen:
                continue
            seen.add(low)
            labels.append(f"{name} ({ct})")
            if len(labels) >= max_labels:
                return fg_title, labels
    return fg_title, labels


def list_numbered_uia_targets(*, max_items: int = 48, timeout_s: float = 1.5) -> tuple[int, list[dict[str, Any]]]:
    """Enumerate visible interactive UIA controls on the foreground window with numbered IDs (1..max_items)."""
    cap = max(1, min(48, int(max_items or 48)))
    try:
        fg = int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        fg = 0
    if not fg:
        return 0, []
    lines = _PS_BRIDGE.request({"op": "uia_find", "fg": fg}, timeout_s=timeout_s)
    interactive = _INVOKE_TYPES | _VALUE_TYPES
    raw_items: list[dict[str, Any]] = []
    seen_pts: list[tuple[int, int]] = []
    for line in lines:
        parts = line.split("|", 7)
        if len(parts) != 8:
            continue
        try:
            cx, cy, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
        except ValueError:
            continue
        if w <= 4 or h <= 4:
            continue
        ct = parts[6].strip()
        if ct not in interactive:
            continue
        if any(abs(cx - px) < 18 and abs(cy - py) < 18 for px, py in seen_pts):
            continue
        seen_pts.append((cx, cy))
        name = _WS_RE.sub(" ", parts[7]).strip()[:60]
        raw_items.append(
            {
                "x": cx,
                "y": cy,
                "left": cx - (w // 2),
                "top": cy - (h // 2),
                "w": w,
                "h": h,
                "type": ct,
                "name": name,
            }
        )
    raw_items.sort(key=lambda d: (d["top"] // 16, d["left"]))
    numbered = [{**item, "num": idx} for idx, item in enumerate(raw_items[:cap], start=1)]
    return fg, numbered


def capture_screen_png(*, max_width: int = 1024) -> bytes | None:
    """Capture downscaled PNG bytes of the primary screen for optional multimodal vision QA."""
    import io

    try:
        import mss
        from PIL import Image
    except Exception:
        return None
    mss_cls = getattr(mss, "MSS", mss.mss)
    with mss_cls() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        if img.width > max_width and max_width > 0:
            nh = max(1, int(img.height * (max_width / img.width)))
            img = img.resize((max_width, nh))
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def uia_dump_hwnd(hwnd: int, *, timeout_s: float = 4.0) -> list[dict[str, Any]]:
    """Read-only UIA descendant text dump scoped strictly to one window HWND (skips IsPassword & IsOffscreen)."""
    if os.name != "nt" or not hwnd:
        return []
    lines = _PS_BRIDGE.request({"op": "uia_hwnd_dump", "hwnd": int(hwnd)}, timeout_s=timeout_s)
    out: list[dict[str, Any]] = []
    for ln in lines:
        if ln.startswith("ERR|"):
            continue
        parts = ln.split("|", 5)
        if len(parts) != 6:
            continue
        try:
            x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        name = parts[5].strip()
        if not name:
            continue
        out.append({"x": x, "y": y, "w": w, "h": h, "control_type": parts[4].strip(), "text": name})
    return out


def probe_ide_chat_uia(
    hwnd: int,
    *,
    max_nodes: int = 2500,
    max_chars: int = 32000,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Read-only Antigravity/Electron UIA chat probe (includes off-screen text, skips passwords)."""
    if os.name != "nt" or not hwnd:
        return {"ok": False, "error": "uia_unavailable"}
    lines = _PS_BRIDGE.request(
        {
            "op": "uia_ide_chat_probe",
            "hwnd": int(hwnd),
            "max_nodes": max(200, min(5000, int(max_nodes))),
            "max_chars": max(1000, min(64000, int(max_chars))),
        },
        timeout_s=timeout_s,
    )
    for ln in lines:
        s = (ln or "").strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                data = json.loads(s)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        if s.startswith("ERR|"):
            return {"ok": False, "error": s[4:].strip() or "uia_error"}
    return {"ok": False, "error": "empty_uia_probe"}


def invoke_ide_last_copy_uia(hwnd: int, copy_index: int, *, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Invoke the verified 'Copy' button inside the last 'Response actions' group ONLY."""
    if os.name != "nt" or not hwnd or int(copy_index) < 0:
        return False, "invalid_target"
    lines = _PS_BRIDGE.request(
        {"op": "uia_ide_invoke_copy", "hwnd": int(hwnd), "copy_index": int(copy_index)},
        timeout_s=timeout_s,
    )
    for ln in lines:
        s = (ln or "").strip()
        if s.startswith("OK|"):
            return True, s[3:] or "invoked"
        if s.startswith("FAIL|") or s.startswith("ERR|"):
            return False, s.split("|", 1)[1].strip()
    return False, "no_response"


def get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return (left, top, width, height) for a specific HWND, or None."""
    if os.name != "nt" or not hwnd:
        return None
    try:
        from ctypes import wintypes

        r = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(r)):
            return None
        w, h = int(r.right - r.left), int(r.bottom - r.top)
        if w < 40 or h < 40:
            return None
        return int(r.left), int(r.top), w, h
    except Exception:
        return None


def capture_window_ocr_text(hwnd: int, *, max_chars: int = 8000, timeout_s: float = 4.5) -> str:
    """Read visible text inside a specific HWND's screen rectangle via local WinRT OCR (0 VRAM, no cloud)."""
    rect = get_window_rect(hwnd)
    if rect is None:
        return ""
    try:
        import mss  # type: ignore
        from PIL import Image
    except Exception:
        return ""
    left, top, w, h = rect
    try:
        with mss.mss() as sct:
            shot = sct.grab({"left": left, "top": top, "width": w, "height": h})
            img = Image.frombytes("RGB", shot.size, shot.rgb)
    except Exception:
        return ""
    return read_text_from_image(img, off_x=left, off_y=top, max_chars=max_chars, timeout_s=timeout_s)


def read_screen_text(*, max_chars: int = 3200, timeout_s: float = 4.5) -> tuple[str, str]:
    """Read visible on-screen text lines via WinRT OCR (0 VRAM) plus foreground window title."""
    fg_title = get_foreground_title()
    boxes = _ocr_screen_boxes(timeout_s=timeout_s)
    if not boxes:
        return fg_title, ""
    by_line: dict[int, list[str]] = {}
    for b in sorted(boxes, key=lambda item: (item.line_id, item.x)):
        by_line.setdefault(b.line_id, []).append(b.text)
    lines = [" ".join(words) for _, words in sorted(by_line.items()) if words]
    joined = "\n".join(lines).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "..."
    return fg_title, joined


def find_target_xy(
    query: str,
    *,
    use_uia: bool = True,
    use_ocr: bool = True,
) -> tuple[int, int, str] | None:
    """Find best screen (x, y) pixel center for query using UIA first, then WinRT OCR."""
    q = (query or "").strip()
    if not q:
        return None
    if use_uia:
        hit = find_via_uia(q)
        if hit is not None:
            return hit
    if use_ocr:
        hit = find_via_ocr(q)
        if hit is not None:
            return hit
    return None


def collect_uia_candidates(
    query: str,
    *,
    prefer_action: str = "invoke",
    max_items: int = 12,
    timeout_s: float = 3.5,
) -> list[dict[str, Any]]:
    """Collect all matching UIA candidates in the foreground window (does not click)."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        fg = int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return []
    if not fg:
        return []
    lines = _PS_BRIDGE.request({"op": "uia_find", "fg": fg}, timeout_s=timeout_s)
    preferred = _VALUE_TYPES if prefer_action == "value" else _INVOKE_TYPES
    out: list[dict[str, Any]] = []
    for line in lines:
        parts = line.split("|", 7)
        if len(parts) != 8:
            continue
        try:
            cx, cy, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
        except ValueError:
            continue
        if w <= 2 or h <= 2:
            continue
        ct = parts[6].strip()
        name = parts[7].strip()
        sc = score_label_match(q, name)
        if sc <= 0.0:
            continue
        if ct in preferred:
            sc = min(1.0, sc + 0.05)
        out.append(
            {
                "x": cx,
                "y": cy,
                "w": w,
                "h": h,
                "label": name,
                "source": "uia",
                "score": sc,
                "control_type": ct,
            }
        )
    out.sort(key=lambda d: (float(d["score"]), -(int(d["w"]) * int(d["h"]))), reverse=True)
    return out[: max(1, int(max_items))]


def collect_ocr_candidates(
    query: str,
    *,
    max_items: int = 12,
    timeout_s: float = 4.5,
) -> list[dict[str, Any]]:
    """Collect all matching non-overlapping OCR line-span candidates on screen."""
    q = (query or "").strip()
    if not q:
        return []
    words = _ocr_screen_boxes(timeout_s=timeout_s)
    if not words:
        return []
    by_line: dict[int, list[ScreenBox]] = {}
    for w in words:
        by_line.setdefault(w.line_id, []).append(w)
    q_words = len(_norm(strip_ui_filler(q)).split())
    max_span = max(1, min(6, q_words + 2))
    raw_hits: list[dict[str, Any]] = []
    for line_boxes in by_line.values():
        n = len(line_boxes)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_span) + 1):
                span = line_boxes[i:j]
                phrase = " ".join(b.text for b in span)
                sc = score_label_match(q, phrase)
                if sc <= 0.0:
                    continue
                x1 = min(b.x for b in span)
                y1 = min(b.y for b in span)
                x2 = max(b.x + b.w for b in span)
                y2 = max(b.y + b.h for b in span)
                raw_hits.append(
                    {
                        "x": (x1 + x2) // 2,
                        "y": (y1 + y2) // 2,
                        "w": max(8, x2 - x1),
                        "h": max(8, y2 - y1),
                        "label": phrase,
                        "source": "ocr",
                        "score": sc,
                        "control_type": "text",
                    }
                )
    raw_hits.sort(key=lambda d: (float(d["score"]), -(int(d["w"]) * int(d["h"]))), reverse=True)
    kept: list[dict[str, Any]] = []
    for h in raw_hits:
        if any(abs(int(h["x"]) - int(k["x"])) < 24 and abs(int(h["y"]) - int(k["y"])) < 18 for k in kept):
            continue
        kept.append(h)
        if len(kept) >= max(1, int(max_items)):
            break
    return kept


def capture_roi_png(
    rect: tuple[int, int, int, int] | None = None,
    *,
    max_width: int = 960,
) -> tuple[bytes | None, tuple[int, int, int, int] | None]:
    """Capture active window ROI (or primary monitor) as downscaled PNG with exact screen origin."""
    import io

    try:
        import mss
        from PIL import Image
    except Exception:
        return None, None
    try:
        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            if rect and rect[2] >= 64 and rect[3] >= 64:
                mon = {
                    "left": int(rect[0]),
                    "top": int(rect[1]),
                    "width": int(rect[2]),
                    "height": int(rect[3]),
                }
            else:
                base = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                mon = {
                    "left": int(base["left"]),
                    "top": int(base["top"]),
                    "width": int(base["width"]),
                    "height": int(base["height"]),
                }
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            if max_width > 0 and img.width > max_width:
                nh = max(1, int(img.height * (max_width / img.width)))
                img = img.resize((max_width, nh))
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), (mon["left"], mon["top"], mon["width"], mon["height"])
    except Exception:
        return None, None


def resolve_target_fused(
    query: str,
    *,
    use_uia: bool = True,
    use_ocr: bool = True,
    prefer_action: str = "invoke",
):
    """Collect UIA + OCR candidates, fuse overlapping hits, and detect duplicate ambiguity."""
    from .visual_target import decide_target

    q = (query or "").strip()
    if not q:
        return decide_target([], [])
    u_cands = collect_uia_candidates(q, prefer_action=prefer_action) if use_uia else []
    o_cands = collect_ocr_candidates(q) if use_ocr else []
    return decide_target(u_cands, o_cands)
