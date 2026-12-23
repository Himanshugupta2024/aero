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
from typing import Any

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
$script:FfUtf8NoBom = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $script:FfUtf8NoBom
[Console]::OutputEncoding = $script:FfUtf8NoBom
$OutputEncoding = $script:FfUtf8NoBom
Add-Type -TypeDefinition '
using System;
using System.Runtime.InteropServices;
public static class FfDpi {
    [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr ctx);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr FindWindow(string cls, string name);
}
' | Out-Null
try {
    if (-not [FfDpi]::SetProcessDpiAwarenessContext([IntPtr](-4))) {
        [FfDpi]::SetProcessDPIAware() | Out-Null
    }
} catch {
    [FfDpi]::SetProcessDPIAware() | Out-Null
}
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
function FfGetIdeChatScope($root) {
    $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
    $inputAnchor = $null
    try {
        $aidCond = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty,
            "antigravity.agentSidePanelInputBox"
        )
        $inputAnchor = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $aidCond)
    } catch {}
    if ($null -eq $inputAnchor) {
        try {
            $nmCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::NameProperty,
                "Message input"
            )
            $candMsg = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $nmCond)
            if ($null -ne $candMsg) {
                $mct = ($candMsg.Current.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                if ($mct -eq "ComboBox" -or $mct -eq "Edit") { $inputAnchor = $candMsg }
            }
        } catch {}
    }
    if ($null -eq $inputAnchor) {
        return @{ scopeRoot = $root; inputAnchor = $null; verified = $false }
    }
    $cur = $inputAnchor
    $bestScope = $null
    for ($hop = 0; $hop -lt 8; $hop++) {
        try {
            $par = $walker.GetParent($cur)
            if ($null -eq $par) { break }
            if ($par.Equals($root)) {
                if ($null -eq $bestScope) { $bestScope = $par }
                break
            }
            $pc = $par.Current
            $pct = ($pc.ControlType.ProgrammaticName -replace "^ControlType\.", "")
            $pnm = ([string]$pc.Name).Trim().ToLower()
            $paid = ([string]$pc.AutomationId).Trim().ToLower()
            $hasTurnCue = $false
            try {
                $raCond = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::NameProperty,
                    "Response actions"
                )
                $exCond = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::NameProperty,
                    "Expand message"
                )
                if ($null -ne $par.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $raCond) -or
                    $null -ne $par.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $exCond)) {
                    $hasTurnCue = $true
                }
            } catch {}
            if ($hasTurnCue) {
                $bestScope = $par
                break
            }
            if ($pct -eq "Document" -and $paid -eq "rootwebarea") {
                $bestScope = $par
                break
            }
            if ($pnm -match "(agent|chat|conversation|side\s*panel)" -or $paid -match "(agent|chat|conversation|sidepanel)") {
                $bestScope = $par
            }
            $cur = $par
        } catch { break }
    }
    return @{ scopeRoot = $(if ($null -ne $bestScope) { $bestScope } else { $root }); inputAnchor = $inputAnchor; verified = $true }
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
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output '{"ok":false,"error":"root_null"}'
            } else {
                $maxNodes = if ($req.max_nodes) { [int]$req.max_nodes } else { 2500 }
                $maxChars = if ($req.max_chars) { [int]$req.max_chars } else { 32000 }
                $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
                $inputAnchor = $null
                $inputEdit = $null
                $hasInput = $false
                $inputDisabled = $false
                $inputRect = $null
                $inputValueLen = 0
                $chatPanelVerified = $false
                $convTitle = ""

                $scopeInfo = FfGetIdeChatScope $root
                $inputAnchor = $scopeInfo.inputAnchor
                $scopeRoot = $scopeInfo.scopeRoot
                $chatPanelVerified = [bool]$scopeInfo.verified
                if ($null -ne $inputAnchor) {
                    $hasInput = $true
                    $act = ($inputAnchor.Current.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    if ($act -in @("Edit", "ComboBox", "Document") -and -not $inputAnchor.Current.IsPassword) {
                        $inputEdit = $inputAnchor
                    } else {
                        try {
                            $subEls = $inputAnchor.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
                            for ($si = 0; $si -lt [Math]::Min(40, $subEls.Count); $si++) {
                                $se = $subEls.Item($si)
                                $sc = $se.Current
                                if ($sc.IsPassword) { continue }
                                $sct = ($sc.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                                if ($sct -in @("Edit", "ComboBox", "Document")) {
                                    $inputEdit = $se
                                    break
                                }
                            }
                        } catch {}
                    }
                    $boxEl = if ($null -ne $inputEdit) { $inputEdit } else { $inputAnchor }
                    try {
                        if (-not $boxEl.Current.IsEnabled) { $inputDisabled = $true }
                        $br = $boxEl.Current.BoundingRectangle
                        if (-not [double]::IsInfinity($br.X) -and -not [double]::IsInfinity($br.Width) -and $br.Width -gt 4 -and $br.Height -gt 4) {
                            $inputRect = [ordered]@{
                                left = [int]$br.X
                                top = [int]$br.Y
                                width = [int]$br.Width
                                height = [int]$br.Height
                            }
                        }
                    } catch {}
                    try {
                        $vp = $null
                        $tp = $null
                        if ($boxEl.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp)) {
                            $rawVal = [string]$vp.Current.Value
                            if ($null -ne $rawVal) { $inputValueLen = $rawVal.Length }
                        } elseif ($boxEl.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern, [ref]$tp)) {
                            $rawTv = [string]$tp.DocumentRange.GetText(4096)
                            if ($null -ne $rawTv) { $inputValueLen = $rawTv.TrimEnd("`r", "`n").Length }
                        }
                    } catch {}
                }

                $cond = [System.Windows.Automation.Condition]::TrueCondition
                $els = $scopeRoot.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                $lim = [Math]::Min($maxNodes, $els.Count)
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
                        $isOff = $false
                        try { $isOff = [bool]$c.IsOffscreen } catch {}
                        $ct = ($c.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                        $nm = [string]$c.Name
                        $aid = [string]$c.AutomationId
                        $low = $nm.Trim().ToLower()
                        if (-not $chatPanelVerified -and $isOff) { continue }
                        if (-not $hasInput -and ($aid -eq "antigravity.agentSidePanelInputBox" -or (($ct -eq "ComboBox" -or $ct -eq "Edit") -and $low -eq "message input"))) {
                            $hasInput = $true
                            if (-not $c.IsEnabled) {
                                $inputDisabled = $true
                            }
                        }
                        if (-not $convTitle -and $chatPanelVerified -and -not $isOff) {
                            if ($ct -eq "Heading" -and -not [string]::IsNullOrWhiteSpace($nm) -and $nm.Trim().Length -ge 2 -and $nm.Trim().Length -le 120) {
                                $convTitle = $nm.Trim()
                            } elseif ($ct -eq "TabItem" -and -not [string]::IsNullOrWhiteSpace($nm) -and $nm.Trim().Length -le 120) {
                                try {
                                    $selp = $null
                                    if ($el.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$selp) -and $selp.Current.IsSelected) {
                                        $convTitle = $nm.Trim()
                                    }
                                } catch {}
                            }
                        }
                        if ($chatPanelVerified -and $ct -eq "Document" -and $aid -eq "RootWebArea" -and -not $fallbackDoc) {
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
                        if ($ct -eq "Button" -and $c.IsEnabled -and -not $isOff) {
                            if ($low -match "^(stop|stop generating|cancel|abort)$") {
                                $hasStop = $true
                            } elseif ($low -eq "collapse queued messages") {
                                $hasQueued = $true
                            } elseif ($low -match "^(copy code|copy command)$") {
                                $copyCodeCount++
                            } elseif ($low -eq "copy" -and $respActionIndices.Count -gt 0) {
                                $lastRa = $respActionIndices[$respActionIndices.Count - 1]
                                if ($i -gt $lastRa -and ($i - $lastRa) -le 12) {
                                    $lastCopyIdx = $i
                                }
                            } elseif ($chatPanelVerified -and $low -match "^(approve|allow|allow once|always allow|proceed|accept|accept all|run|run command|yes, run|confirm|reject|deny|delete file)$") {
                                $approvalBtns.Add($nm.Trim())
                            }
                        }
                        if ($ct -in @("Text", "ListItem") -and -not [string]::IsNullOrWhiteSpace($nm)) {
                            $allTextParts.Add([pscustomobject]@{ idx = $i; text = $nm; ct = $ct })
                        }
                    } catch {}
                }
                $endIdx = $lim
                $startIdx = 0
                $bounded = $false
                $prevUserEl = $null
                if ($respActionIndices.Count -gt 0) {
                    $endIdx = $respActionIndices[$respActionIndices.Count - 1]
                    $prevRa = if ($respActionIndices.Count -ge 2) { $respActionIndices[$respActionIndices.Count - 2] } else { -1 }
                    $prevUser = -1
                    foreach ($ui in $userTurnIndices) {
                        if ($ui -lt $endIdx -and $ui -gt $prevUser) { $prevUser = $ui }
                    }
                    $startIdx = [Math]::Max($prevRa, $prevUser) + 1
                    if ($prevUser -ge 0 -and $prevUser -ge $prevRa -and $prevUser -lt $lim) {
                        try {
                            $pu = $els.Item($prevUser)
                            if ($pu.Current.ControlType.ProgrammaticName -eq "ControlType.Group" -and ([string]$pu.Current.Name).Trim().ToLower() -eq "expand message") {
                                $prevUserEl = $pu
                            }
                        } catch {}
                    }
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
                            if ($pt.ct -eq "Text") {
                                $inUserPrompt = $false
                                if ($null -ne $prevUserEl -and ($pt.idx - $startIdx) -le 12) {
                                    try {
                                        $anc = $els.Item($pt.idx)
                                        for ($hop = 0; $hop -lt 6; $hop++) {
                                            $anc = $walker.GetParent($anc)
                                            if ($null -eq $anc) { break }
                                            if ([System.Windows.Automation.Automation]::Compare($anc, $prevUserEl)) {
                                                $inUserPrompt = $true
                                                break
                                            }
                                        }
                                    } catch {}
                                }
                                if ($inUserPrompt) { continue }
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
                if (-not $respText -and $chatPanelVerified) {
                    if ($fallbackDoc) {
                        $respText = $fallbackDoc.Trim()
                        $usedFallback = $true
                    } elseif ($allTextParts.Count -gt 0) {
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
                    input_rect = $inputRect
                    input_value_len = $inputValueLen
                    conversation_title = $convTitle
                    chat_panel_verified = $chatPanelVerified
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
        } elseif ($req.op -eq "uia_ide_write_input") {
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output '{"ok":false,"error":"root_null"}'
            } else {
                $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
                $inputAnchor = $null
                try {
                    $aidCond = New-Object System.Windows.Automation.PropertyCondition(
                        [System.Windows.Automation.AutomationElement]::AutomationIdProperty,
                        "antigravity.agentSidePanelInputBox"
                    )
                    $inputAnchor = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $aidCond)
                } catch {}
                if ($null -eq $inputAnchor) {
                    Write-Output '{"ok":false,"error":"input_box_not_found"}'
                } else {
                    $inputEdit = $null
                    $act = ($inputAnchor.Current.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                    if ($act -in @("Edit", "ComboBox", "Document")) {
                        $inputEdit = $inputAnchor
                    } else {
                        try {
                            $subEls = $inputAnchor.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
                            for ($si = 0; $si -lt [Math]::Min(40, $subEls.Count); $si++) {
                                $se = $subEls.Item($si)
                                $sc = $se.Current
                                $sct = ($sc.ControlType.ProgrammaticName -replace "^ControlType\.", "")
                                if ($sct -in @("Edit", "ComboBox", "Document")) {
                                    $inputEdit = $se
                                    break
                                }
                            }
                        } catch {}
                    }
                    if ($null -eq $inputEdit) {
                        Write-Output '{"ok":false,"error":"editable_control_not_found"}'
                    } else {
                        $ec = $inputEdit.Current
                        $enm = ([string]$ec.Name).ToLower()
                        if ($ec.IsPassword -or -not $ec.IsEnabled -or $enm -match "(terminal|password|passcode|otp|pin)") {
                            Write-Output '{"ok":false,"error":"input_blocked_or_disabled"}'
                        } else {
                            $cx = 0; $cy = 0
                            $br = $ec.BoundingRectangle
                            if (-not [double]::IsInfinity($br.X) -and $br.Width -gt 4 -and $br.Height -gt 4) {
                                $cx = [int]($br.X + $br.Width / 2)
                                $cy = [int]($br.Y + $br.Height / 2)
                            }
                            try { $inputEdit.SetFocus() } catch {}
                            $valText = [string]$req.text
                            $written = $false
                            $method = "none"
                            $valLen = 0
                            try {
                                $vp = $null
                                if ($inputEdit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp) -and -not $vp.Current.IsReadOnly) {
                                    $vp.SetValue($valText)
                                    $chk = [string]$vp.Current.Value
                                    if ($null -ne $chk -and $chk.Length -gt 0) {
                                        $written = $true
                                        $method = "value_pattern"
                                        $valLen = $chk.Length
                                    }
                                }
                            } catch {}
                            $submitted = $false
                            if ($written -and [bool]$req.submit) {
                                $comp = $inputAnchor
                                try {
                                    $par = $walker.GetParent($inputAnchor)
                                    if ($null -ne $par -and -not $par.Equals($root)) { $comp = $par }
                                } catch {}
                                try {
                                    $btnCond = New-Object System.Windows.Automation.PropertyCondition(
                                        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                                        [System.Windows.Automation.ControlType]::Button
                                    )
                                    $btns = $comp.FindAll([System.Windows.Automation.TreeScope]::Descendants, $btnCond)
                                    for ($bi = 0; $bi -lt [Math]::Min(30, $btns.Count); $bi++) {
                                        $b = $btns.Item($bi)
                                        $bc = $b.Current
                                        if (-not $bc.IsEnabled -or $bc.IsOffscreen) { continue }
                                        $bnm = ([string]$bc.Name).Trim().ToLower()
                                        if ($bnm -match "^(send|send message|send prompt|submit)$") {
                                            $ip = $null
                                            if ($b.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$ip)) {
                                                $ip.Invoke()
                                                $submitted = $true
                                                $method = "value_pattern+send_button"
                                                break
                                            }
                                        }
                                    }
                                } catch {}
                            }
                            $resObj = [ordered]@{
                                ok = $true
                                typed = $written
                                submitted = $submitted
                                method = $method
                                cx = $cx
                                cy = $cy
                                input_value_len = $valLen
                                error = if ($written) { "" } else { "need_clipboard" }
                            }
                            Write-Output ($resObj | ConvertTo-Json -Compress)
                        }
                    }
                }
            }
        } elseif ($req.op -eq "uia_ide_click_send") {
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output "FAIL|root_null"
            } else {
                $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
                $aidCond = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::AutomationIdProperty,
                    "antigravity.agentSidePanelInputBox"
                )
                $inputAnchor = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $aidCond)
                if ($null -eq $inputAnchor) {
                    Write-Output "FAIL|input_box_not_found"
                } else {
                    $comp = $inputAnchor
                    try {
                        $par = $walker.GetParent($inputAnchor)
                        if ($null -ne $par -and -not $par.Equals($root)) { $comp = $par }
                    } catch {}
                    $btnCond = New-Object System.Windows.Automation.PropertyCondition(
                        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                        [System.Windows.Automation.ControlType]::Button
                    )
                    $btns = $comp.FindAll([System.Windows.Automation.TreeScope]::Descendants, $btnCond)
                    $clicked = $false
                    for ($bi = 0; $bi -lt [Math]::Min(30, $btns.Count); $bi++) {
                        $b = $btns.Item($bi)
                        $bc = $b.Current
                        if (-not $bc.IsEnabled -or $bc.IsOffscreen) { continue }
                        $bnm = ([string]$bc.Name).Trim().ToLower()
                        if ($bnm -match "^(send|send message|send prompt|submit)$") {
                            $ip = $null
                            if ($b.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$ip)) {
                                $ip.Invoke()
                                $clicked = $true
                                break
                            }
                        }
                    }
                    if ($clicked) { Write-Output "OK|send_button" } else { Write-Output "FAIL|no_send_button" }
                }
            }
        } elseif ($req.op -eq "uia_ide_invoke_copy") {
            $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][Int64]$req.hwnd)
            if ($null -eq $root) {
                Write-Output "FAIL|root_null"
            } else {
                $scopeInfo = FfGetIdeChatScope $root
                $els = $scopeInfo.scopeRoot.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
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
        } elseif ($req.op -eq "uia_password_rects") {
            $maxRects = if ($req.max_rects) { [Math]::Max(1, [Math]::Min(128, [int]$req.max_rects)) } else { 32 }
            $reqHwnd = [Int64]$req.hwnd
            $roots = @()
            if ($reqHwnd -gt 0) {
                $rEl = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]::new($reqHwnd))
                if ($null -ne $rEl) { $roots += $rEl }
            } else {
                $roots = FfGetRoots ([Int64]$req.fg)
            }
            $pwCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::IsPasswordProperty,
                $true
            )
            $emitted = 0
            for ($ri = 0; $ri -lt $roots.Count -and $emitted -lt $maxRects; $ri++) {
                $root = $roots[$ri]
                if ($null -eq $root) { continue }
                try {
                    $els = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $pwCond)
                    $lim = [Math]::Min(512, $els.Count)
                    for ($i = 0; $i -lt $lim -and $emitted -lt $maxRects; $i++) {
                        $c = $els.Item($i).Current
                        if (-not $c.IsPassword -or $c.IsOffscreen) { continue }
                        $r = $c.BoundingRectangle
                        if ($r.Width -lt 2 -or $r.Height -lt 2 -or [double]::IsNaN($r.Width) -or [double]::IsNaN($r.Height) -or [double]::IsNaN($r.X) -or [double]::IsNaN($r.Y) -or [double]::IsInfinity($r.Width) -or [double]::IsInfinity($r.Height) -or [double]::IsInfinity($r.X) -or [double]::IsInfinity($r.Y)) { continue }
                        Write-Output ("" + [int]$r.X + "|" + [int]$r.Y + "|" + [int]$r.Width + "|" + [int]$r.Height)
                        $emitted++
                    }
                } catch {}
            }
        } elseif ($req.op -eq "ocr_b64") {
            if ($null -ne $script:FfOcrEngine -and -not [string]::IsNullOrWhiteSpace([string]$req.png_b64)) {
                $bytes = [Convert]::FromBase64String([string]$req.png_b64)
                $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
                $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
                try {
                    $writer.WriteBytes($bytes)
                    $null = FfAwait ($writer.StoreAsync()) ([UInt32])
                    $null = FfAwait ($writer.FlushAsync()) ([Boolean])
                    $null = $writer.DetachStream()
                    $stream.Seek(0)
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
                } finally {
                    $writer.Dispose()
                    $stream.Dispose()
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
            # Close stdin first (signals EOF to PowerShell), kill process tree to break any
            # blocked stdout read in _pump, then close stdout/stderr without deadlocking.
            if p.stdin is not None:
                try:
                    p.stdin.close()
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
            for stream in (p.stdout, p.stderr):
                if stream is not None:
                    try:
                        stream.close()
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
        if killswitch is not None and getattr(killswitch, "stopped", False) is True:
            return []
        t_start = time.monotonic()
        from . import uia_com

        com_lines = uia_com.dispatch(payload, timeout_s=timeout_s, killswitch=killswitch)
        if com_lines is not None:
            return com_lines
        rem_budget = float(timeout_s) - (time.monotonic() - t_start)
        if rem_budget < 0.15:
            return []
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
            t_end = t_start + float(timeout_s)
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


def _select_monitor_for_rect(sct, rect: tuple[int, int, int, int] | None = None) -> dict:
    """Pick the mss monitor dict overlapping rect most (fallback: primary monitor or virtual monitors[0])."""
    monitors = list(getattr(sct, "monitors", None) or [])
    if not monitors:
        return {"left": 0, "top": 0, "width": 1920, "height": 1080}
    if len(monitors) == 1:
        return monitors[0]
    physical = monitors[1:]
    if rect is not None and len(rect) == 4:
        rx, ry, rw, rh = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        rx2, ry2 = rx + max(1, rw), ry + max(1, rh)
        best_mon = None
        best_area = 0
        for m in physical:
            mx, my = int(m.get("left", 0)), int(m.get("top", 0))
            mx2, my2 = mx + int(m.get("width", 0)), my + int(m.get("height", 0))
            ix = max(0, min(rx2, mx2) - max(rx, mx))
            iy = max(0, min(ry2, my2) - max(ry, my))
            area = ix * iy
            if area > best_area:
                best_area = area
                best_mon = m
        if best_mon is not None:
            return best_mon
        return monitors[0]
    return physical[0]


def _is_capture_blocked(title: str | None = None, proc_name: str = "") -> bool:
    """Fail-safe sensitive-window guard for screen capture helpers."""
    try:
        from .visual_target import is_sensitive_window

        if title is None or not proc_name:
            if os.name == "nt":
                fg = int(ctypes.windll.user32.GetForegroundWindow())
                if fg:
                    fg_t, fg_p = _hwnd_title_and_proc(fg)
                    if title is None:
                        title = fg_t
                    if not proc_name:
                        proc_name = fg_p
        return bool(is_sensitive_window(title or "", proc_name))
    except Exception:
        return False


_FRAME_CACHE_LOCK = threading.Lock()
_FRAME_CACHE: dict[str, Any] = {"ts": 0.0, "rect": None, "img": None, "off_x": 0, "off_y": 0, "gray": None}


def create_mss() -> Any:
    """Instantiate mss.MSS when available, lazily falling back to mss.mss only if MSS is missing."""
    import mss

    try:
        mss_cls = mss.MSS
    except AttributeError:
        return mss.mss()
    if mss_cls is None:
        return mss.mss()
    return mss_cls()


def capture_and_save_screenshot(
    *,
    out_dir: Path | None = None,
    allow_sensitive: bool = False,
    prefer_wgc: bool = True,
    filename_prefix: str = "aero_screenshot",
) -> dict[str, Any]:
    """Capture current non-sensitive screen directly via WGC (fallback MSS) and save locally.

    Completely decoupled from UIA element search. Verifies saved PNG exists, is non-empty,
    and is readable via PIL before returning the local artifact path. Never uploads/shares.
    """
    from datetime import datetime
    from pathlib import Path
    from .artifact_store import default_artifacts_dir
    from .permission_policy import is_protected_path
    from .visual_target import is_sensitive_window

    if not allow_sensitive:
        if _is_capture_blocked():
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "path": "", "backend": "none"}
        try:
            fg_title = get_foreground_title()
            from .screen_context import _get_foreground_process_name

            fg_proc = _get_foreground_process_name()
            if (fg_title or fg_proc) and is_sensitive_window(fg_title, process_name=fg_proc):
                return {"ok": False, "blocked": True, "reason": "sensitive_window", "path": "", "backend": "none"}
        except Exception:
            pass

    target_dir = Path(out_dir) if out_dir is not None else (default_artifacts_dir() / "screenshots")
    prot, prot_why = is_protected_path(target_dir)
    if prot:
        return {"ok": False, "blocked": True, "reason": prot_why or "protected_path", "path": "", "backend": "none"}

    img = None
    backend_used = ""
    if prefer_wgc and os.name == "nt":
        try:
            from .live_capture import CaptureTarget, WgcBridgeBackend, default_wgc_bridge_exe

            wgc_exe = default_wgc_bridge_exe()
            if wgc_exe:
                wgc = WgcBridgeBackend(bridge_exe=wgc_exe, max_width=1920)
                try:
                    if wgc.start(CaptureTarget(kind="monitor", monitor_index=1), fps=6.0):
                        deadline = time.monotonic() + 2.0
                        while time.monotonic() < deadline:
                            frm = wgc.buffer.pop_latest(max_age_ms=2000.0)
                            if frm is not None and frm.image is not None:
                                img = frm.image.copy()
                                frm.release()
                                backend_used = "wgc"
                                break
                            time.sleep(0.05)
                finally:
                    wgc.stop()
        except Exception:
            img = None

    if img is None:
        snap = capture_screen_frame(allow_sensitive=allow_sensitive)
        if snap is None:
            return {"ok": False, "blocked": not allow_sensitive and _is_capture_blocked(), "reason": "capture_unavailable", "path": "", "backend": "none"}
        img = snap[0]
        backend_used = "mss"

    try:
        from PIL import Image

        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", filename_prefix or "aero_screenshot").strip("_") or "aero_screenshot"
        out_path = target_dir / f"{safe_prefix}_{stamp}.png"
        tmp_path = out_path.with_suffix(".png.tmp")
        img.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
        size_bytes = int(out_path.stat().st_size) if out_path.is_file() else 0
        if size_bytes <= 0:
            return {"ok": False, "blocked": False, "reason": "empty_screenshot", "path": "", "backend": backend_used}
        with Image.open(out_path) as check_img:
            check_img.verify()
        return {
            "ok": True,
            "blocked": False,
            "reason": "",
            "path": str(out_path),
            "width": int(img.width),
            "height": int(img.height),
            "size_bytes": size_bytes,
            "backend": backend_used,
            "destination": "local",
            "share": False,
            "upload": False,
            "send_external": False,
        }
    except Exception as exc:
        return {"ok": False, "blocked": False, "reason": f"save_failed:{type(exc).__name__}", "path": "", "backend": backend_used}
    finally:
        if img is not None and hasattr(img, "close"):
            try:
                img.close()
            except Exception:
                pass


def capture_screen_frame(*, allow_sensitive: bool = False):
    """Capture one RGB PIL.Image of the monitor containing the foreground window (returns (img, off_x, off_y) or None)."""
    if not allow_sensitive and _is_capture_blocked():
        return None
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        rect = get_foreground_rect() if os.name == "nt" else None
        with create_mss() as sct:
            mon = _select_monitor_for_rect(sct, rect)
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            return img, int(mon.get("left", 0)), int(mon.get("top", 0))
    except Exception:
        return None


def capture_frame_if_changed(
    rect: tuple[int, int, int, int] | None = None,
    *,
    min_interval_s: float = 0.25,
    min_mad: float = 1.5,
    allow_sensitive: bool = False,
):
    """Throttled capture returning (img, off_x, off_y, changed, diff_mad) using mean_abs_diff gating."""
    if not allow_sensitive and _is_capture_blocked():
        return None, 0, 0, False, 0.0
    now = time.monotonic()
    with _FRAME_CACHE_LOCK:
        cached_img = _FRAME_CACHE["img"]
        cached_ts = float(_FRAME_CACHE["ts"])
        cached_rect = _FRAME_CACHE["rect"]
        cached_ox = int(_FRAME_CACHE["off_x"])
        cached_oy = int(_FRAME_CACHE["off_y"])
        cached_gray = _FRAME_CACHE["gray"]
    if cached_img is not None and cached_rect == rect and (now - cached_ts) < max(0.0, float(min_interval_s)):
        return cached_img, cached_ox, cached_oy, False, 0.0
    snap = capture_screen_frame(allow_sensitive=allow_sensitive)
    if snap is None:
        return None, 0, 0, False, 0.0
    img, ox, oy = snap
    gray = crop_gray_roi(img, rect, off_x=ox, off_y=oy)
    diff = mean_abs_diff(cached_gray, gray) if (cached_gray is not None and gray is not None and cached_rect == rect) else 255.0
    changed = (cached_gray is None or cached_rect != rect or diff >= float(min_mad))
    with _FRAME_CACHE_LOCK:
        _FRAME_CACHE.update({"ts": now, "rect": rect, "img": img, "off_x": ox, "off_y": oy, "gray": gray})
    return img, ox, oy, changed, diff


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
    import io

    try:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        lines = _PS_BRIDGE.request({"op": "ocr_b64", "png_b64": png_b64}, timeout_s=timeout_s)
    except Exception:
        return []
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
    """Capture a lightweight grayscale frame for 0-VRAM visual diff verification (monitor-aware)."""
    if _is_capture_blocked():
        return None
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        with create_mss() as sct:
            mon = _select_monitor_for_rect(sct, rect)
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


def _ocr_screen_boxes(*, timeout_s: float = 4.5, allow_sensitive: bool = False) -> list[ScreenBox]:
    """Capture active monitor via mss and extract OCR word boxes via warm WinRT OCR."""
    snap = capture_screen_frame(allow_sensitive=allow_sensitive)
    if snap is None:
        return []
    img, off_x, off_y = snap
    return _ocr_boxes_from_image(img, off_x=off_x, off_y=off_y, timeout_s=timeout_s)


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
        return "" if title in {"AeroOverlay", "AeroPointer", "AeroNumbers", "Aero Control Bar"} else title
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


def capture_screen_png(*, max_width: int = 1024, allow_sensitive: bool = False) -> bytes | None:
    """Capture downscaled PNG bytes of the active monitor for optional multimodal vision QA."""
    if not allow_sensitive and _is_capture_blocked():
        return None
    snap = capture_screen_frame(allow_sensitive=allow_sensitive)
    if snap is None:
        return None
    return encode_png_from_image(snap[0], max_width=max_width)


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


def uia_password_rects_checked(
    hwnd: int = 0,
    *,
    timeout_s: float = 1.5,
    max_rects: int = 32,
) -> tuple[list[dict[str, int]], bool, str]:
    """Return `(rects, ok, err)` for visible UIA IsPassword elements (never reads text/value/length)."""
    if os.name != "nt":
        return [], True, ""
    cap = max(0, min(128, int(max_rects)))
    if cap <= 0:
        return [], True, ""
    target_hwnd = int(hwnd or 0)
    fg = 0
    if target_hwnd <= 0:
        try:
            fg = int(ctypes.windll.user32.GetForegroundWindow())
        except Exception as exc:
            return [], False, f"fg_error:{type(exc).__name__}"
        if not fg:
            return [], True, ""
    try:
        lines = _PS_BRIDGE.request(
            {
                "op": "uia_password_rects",
                "hwnd": target_hwnd if target_hwnd > 0 else 0,
                "fg": fg,
                "max_rects": cap,
            },
            timeout_s=max(0.1, float(timeout_s)),
        )
    except Exception as exc:
        return [], False, f"bridge_error:{type(exc).__name__}"
    rects: list[dict[str, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    err_msg = ""
    for ln in lines:
        s = (ln or "").strip()
        if not s:
            continue
        if s.startswith("ERR|"):
            if not err_msg:
                err_msg = s[4:].strip() or "uia_error"
            continue
        parts = s.split("|")
        if len(parts) != 4:
            continue
        try:
            x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        if w < 2 or h < 2:
            continue
        key = (x, y, w, h)
        if key in seen:
            continue
        seen.add(key)
        rects.append({"x": x, "y": y, "w": w, "h": h})
        if len(rects) >= cap:
            break
    if err_msg and not rects:
        return [], False, err_msg
    return rects, True, ""


def uia_password_rects(
    hwnd: int = 0,
    *,
    timeout_s: float = 1.5,
    max_rects: int = 32,
) -> list[dict[str, int]]:
    """Return physical screen rects for visible UIA IsPassword elements ONLY (never reads text, value, or length)."""
    rects, _ok, _err = uia_password_rects_checked(hwnd=hwnd, timeout_s=timeout_s, max_rects=max_rects)
    return rects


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


def _hwnd_title_and_proc(hwnd: int) -> tuple[str, str]:
    """Return (window_title, process_basename_lower) for an HWND on Windows."""
    if os.name != "nt" or not hwnd:
        return "", ""
    try:
        from ctypes import wintypes
        from .window_reuse import get_process_exe_path

        u32 = ctypes.windll.user32
        length = int(u32.GetWindowTextLengthW(int(hwnd)))
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            u32.GetWindowTextW(int(hwnd), buf, length + 1)
            title = buf.value.strip()
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        full = get_process_exe_path(int(pid.value))
        proc = os.path.basename(full).lower() if full else ""
        return title, proc
    except Exception:
        return "", ""


def snapshot_clipboard_state() -> dict[str, Any]:
    """Capture current clipboard formats safely (empty, text, or non-text raw bytes)."""
    snap: dict[str, Any] = {"ok": False, "empty": True, "formats": {}}
    if os.name != "nt":
        return snap
    try:
        import win32clipboard  # type: ignore[import-untyped]
        import win32con  # type: ignore[import-untyped]

        # Skip pointer/GDI handle formats that cannot be safely serialized as raw bytes.
        _UNSAFE_HANDLE_FMTS = frozenset({
            win32con.CF_BITMAP,
            win32con.CF_METAFILEPICT,
            win32con.CF_ENHMETAFILE,
            win32con.CF_PALETTE,
            win32con.CF_HDROP,
            win32con.CF_DIB,
            win32con.CF_DIBV5,
        })
        win32clipboard.OpenClipboard()
        try:
            fmt = win32clipboard.EnumClipboardFormats(0)
            found_any = False
            while fmt:
                found_any = True
                if fmt not in _UNSAFE_HANDLE_FMTS:
                    try:
                        data = win32clipboard.GetClipboardData(fmt)
                        if isinstance(data, (bytes, str)):
                            snap["formats"][int(fmt)] = data
                    except Exception:
                        pass
                fmt = win32clipboard.EnumClipboardFormats(fmt)
            snap["empty"] = not found_any
            snap["ok"] = True
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        return snap
    return snap


def write_clipboard_image_png(image: Any) -> bool:
    """Copy a PIL Image to the Windows clipboard as CF_DIB (in-memory only, zero temp files)."""
    if os.name != "nt" or image is None:
        return False
    try:
        import io
        import win32clipboard  # type: ignore[import-untyped]
        import win32con  # type: ignore[import-untyped]

        buf = io.BytesIO()
        rgb = image.convert("RGB")
        rgb.save(buf, format="BMP")
        # Strip the 14-byte BITMAPFILEHEADER so Win32 receives a raw CF_DIB payload.
        dib = buf.getvalue()[14:]
        if not dib:
            return False
        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32con.CF_DIB, dib)
            return True
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        return False


def restore_clipboard_state(snap: dict[str, Any]) -> bool:
    """Restore a previously captured clipboard snapshot (including clearing when previously empty)."""
    if os.name != "nt" or not isinstance(snap, dict) or not snap.get("ok"):
        return False
    try:
        import win32clipboard  # type: ignore[import-untyped]

        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            for fmt, val in (snap.get("formats") or {}).items():
                try:
                    win32clipboard.SetClipboardData(int(fmt), val)
                except Exception:
                    pass
            return True
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        return False


def _send_vk_combo(vk_keys: tuple[int, ...]) -> None:
    """Press and release a small key combination via tagged SendInput (OUR_TAG, KEYUP in finally)."""
    from aero_core.act.windows import WindowsBackend

    backend = WindowsBackend()
    pressed: list[int] = []
    try:
        for vk in vk_keys:
            backend._dispatch(backend._vk_inputs(int(vk), up=False))
            pressed.append(int(vk))
        time.sleep(0.02)
    finally:
        for vk in reversed(pressed):
            try:
                backend._dispatch(backend._vk_inputs(vk, up=True))
            except Exception:
                pass


def write_ide_chat_input(
    hwnd: int,
    text: str,
    *,
    submit: bool = False,
    allow_clipboard_fallback: bool = True,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Write text into Antigravity's verified agentSidePanelInputBox (optionally submitting).

    Fail-closed checks: foreground==hwnd, proc in _ANTIGRAVITY_PROCS, !minimized, !is_sensitive_window.
    Uses ValuePattern.SetValue first; falls back to clipboard+Ctrl+V ONLY with element focus and
    full clipboard restore (including empty/non-text prior state).
    """
    from .ide_inspector import _ANTIGRAVITY_PROCS
    from .visual_target import is_sensitive_window

    payload_text = str(text or "")
    target_hwnd = int(hwnd or 0)
    if os.name != "nt" or target_hwnd <= 0:
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "invalid_hwnd", "input_value_len": 0}
    if not payload_text.strip():
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "empty_text", "input_value_len": 0}

    u32 = ctypes.windll.user32
    if u32.IsIconic(target_hwnd):
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "window_minimized", "input_value_len": 0}
    title, proc = _hwnd_title_and_proc(target_hwnd)
    if proc not in _ANTIGRAVITY_PROCS:
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "process_mismatch", "input_value_len": 0}
    if is_sensitive_window(title, process_name=proc):
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "sensitive_blocked", "input_value_len": 0}
    if int(u32.GetForegroundWindow()) != target_hwnd:
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "not_foreground", "input_value_len": 0}

    lines = _PS_BRIDGE.request(
        {
            "op": "uia_ide_write_input",
            "hwnd": target_hwnd,
            "text": payload_text,
            "submit": bool(submit),
        },
        timeout_s=timeout_s,
    )
    ps_res: dict[str, Any] = {}
    for ln in lines:
        s = (ln or "").strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    ps_res = parsed
                    break
            except Exception:
                pass
    if not ps_res:
        return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "empty_uia_write", "input_value_len": 0}
    if not ps_res.get("ok"):
        return {
            "ok": False,
            "typed": False,
            "submitted": False,
            "method": "none",
            "error": str(ps_res.get("error") or "uia_write_failed"),
            "input_value_len": 0,
        }

    typed = bool(ps_res.get("typed"))
    submitted = bool(ps_res.get("submitted"))
    method = str(ps_res.get("method") or "none")
    val_len = int(ps_res.get("input_value_len") or 0)

    if not typed:
        if not allow_clipboard_fallback:
            return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "value_pattern_unavailable", "input_value_len": 0}
        # Re-verify foreground + process + sensitivity immediately before touching clipboard or sending Ctrl+V.
        cur_t, cur_p = _hwnd_title_and_proc(target_hwnd)
        if int(u32.GetForegroundWindow()) != target_hwnd or cur_p not in _ANTIGRAVITY_PROCS or is_sensitive_window(cur_t, cur_p):
            return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "focus_lost", "input_value_len": 0}
        snap = snapshot_clipboard_state()
        try:
            import win32clipboard  # type: ignore[import-untyped]
            import win32con  # type: ignore[import-untyped]

            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, payload_text)
            finally:
                win32clipboard.CloseClipboard()
            if int(u32.GetForegroundWindow()) != target_hwnd:
                return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": "focus_lost", "input_value_len": 0}
            _send_vk_combo((0x11, 0x56))  # Ctrl+V
            time.sleep(0.12)
            typed = True
            method = "clipboard"
            val_len = len(payload_text)
        except Exception as exc:
            return {"ok": False, "typed": False, "submitted": False, "method": "none", "error": f"clipboard_fallback_failed:{type(exc).__name__}", "input_value_len": 0}
        finally:
            restore_clipboard_state(snap)

    if submit and typed and not submitted:
        cur_t, cur_p = _hwnd_title_and_proc(target_hwnd)
        if int(u32.GetForegroundWindow()) != target_hwnd or cur_p not in _ANTIGRAVITY_PROCS or is_sensitive_window(cur_t, cur_p):
            return {"ok": False, "typed": True, "submitted": False, "method": method, "error": "focus_lost_before_submit", "input_value_len": val_len}
        send_lines = _PS_BRIDGE.request({"op": "uia_ide_click_send", "hwnd": target_hwnd}, timeout_s=min(3.5, timeout_s))
        if any((ln or "").strip().startswith("OK|") for ln in send_lines):
            submitted = True
            method = f"{method}+send_button"
        else:
            cur_t2, cur_p2 = _hwnd_title_and_proc(target_hwnd)
            if int(u32.GetForegroundWindow()) != target_hwnd or cur_p2 not in _ANTIGRAVITY_PROCS or is_sensitive_window(cur_t2, cur_p2):
                return {"ok": False, "typed": True, "submitted": False, "method": method, "error": "focus_lost_before_enter", "input_value_len": val_len}
            _send_vk_combo((0x0D,))  # Enter
            submitted = True
            method = f"{method}+enter"

    return {
        "ok": True,
        "typed": typed,
        "submitted": submitted,
        "method": method,
        "error": "",
        "input_value_len": val_len,
    }


def capture_window_ocr_text(
    hwnd: int,
    *,
    max_chars: int = 8000,
    timeout_s: float = 4.5,
    allow_background: bool = False,
    allow_sensitive: bool = False,
) -> str:
    """Read visible text inside a specific HWND's screen rectangle via local WinRT OCR (0 VRAM, no cloud)."""
    if os.name != "nt" or not hwnd:
        return ""
    if not allow_sensitive:
        wt, wp = _hwnd_title_and_proc(int(hwnd))
        if _is_capture_blocked(wt, wp):
            return ""
    try:
        u32 = ctypes.windll.user32
        if u32.IsIconic(int(hwnd)):
            return ""
        if not allow_background and int(u32.GetForegroundWindow()) != int(hwnd):
            return ""
    except Exception:
        if not allow_background:
            return ""
    rect = get_window_rect(hwnd)
    if rect is None:
        return ""
    try:
        from PIL import Image
    except Exception:
        return ""
    left, top, w, h = rect
    try:
        with create_mss() as sct:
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
    allow_sensitive: bool = False,
) -> tuple[bytes | None, tuple[int, int, int, int] | None]:
    """Capture active window ROI (or active monitor) as downscaled PNG with exact screen origin."""
    if not allow_sensitive and _is_capture_blocked():
        return None, None
    import io

    try:
        from PIL import Image
    except Exception:
        return None, None
    try:
        with create_mss() as sct:
            if rect and rect[2] >= 64 and rect[3] >= 64:
                mon = {
                    "left": int(rect[0]),
                    "top": int(rect[1]),
                    "width": int(rect[2]),
                    "height": int(rect[3]),
                }
            else:
                base = _select_monitor_for_rect(sct, get_foreground_rect() if os.name == "nt" else None)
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
