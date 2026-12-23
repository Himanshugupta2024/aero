using System.Text.Json;

namespace AeroCaptureBridge;

internal static class Program
{
    private const int MaxCommandLineChars = 16384;

    private static int Main(string[] args)
    {
        bool enableInput = args.Any(a => string.Equals(a, "--enable-input", StringComparison.OrdinalIgnoreCase));
        // Strictly local anonymous-pipe IPC (zero network ports, zero disk frame persistence).
        using var stdout = Console.OpenStandardOutput();
        using var stdin = new StreamReader(Console.OpenStandardInput());
        using var session = new WgcSession(stdout);
        using InputLoop? inputLoop = enableInput
            ? new InputLoop((ev, detail) => session.EmitEvent(ev, detail))
            : null;

        session.EmitEvent(
            "ready",
            $"ipc_version={WgcSession.DefaultIpcVersion};max_ipc_version={WgcSession.IpcVersion};bridge_version={WgcSession.BridgeVersion};wgc_supported={session.IsSupported()};input_enabled={enableInput}");

        try
        {
            while (stdin.ReadLine() is { } line)
            {
                if (string.IsNullOrWhiteSpace(line))
                    continue;
                if (line.Length > MaxCommandLineChars)
                {
                    session.EmitEvent("error", "cmd_too_large");
                    continue;
                }
                string cmd = "";
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    cmd = root.TryGetProperty("cmd", out var c) && c.ValueKind == JsonValueKind.String
                        ? (c.GetString() ?? "").ToLowerInvariant()
                        : "";
                    switch (cmd)
                    {
                        case "start":
                        {
                            string kind = root.TryGetProperty("kind", out var k) && k.ValueKind == JsonValueKind.String
                                ? (k.GetString() ?? "window")
                                : "window";
                            long hwnd = root.TryGetProperty("hwnd", out var h) && h.ValueKind == JsonValueKind.Number ? h.GetInt64() : 0;
                            int mon = root.TryGetProperty("monitor_index", out var m) && m.ValueKind == JsonValueKind.Number ? m.GetInt32() : 1;
                            double fps = root.TryGetProperty("fps", out var f) && f.ValueKind == JsonValueKind.Number ? f.GetDouble() : 12.0;
                            int maxW = root.TryGetProperty("max_width", out var mw) && mw.ValueKind == JsonValueKind.Number ? mw.GetInt32() : 1280;
                            int maxH = root.TryGetProperty("max_height", out var mh) && mh.ValueKind == JsonValueKind.Number ? mh.GetInt32() : 1280;
                            bool changedOnly = root.TryGetProperty("changed_only", out var co) && co.ValueKind == JsonValueKind.True;
                            int heartbeatMs = root.TryGetProperty("heartbeat_ms", out var hb) && hb.ValueKind == JsonValueKind.Number ? hb.GetInt32() : 2000;
                            double changeThreshold = root.TryGetProperty("change_threshold", out var ct) && ct.ValueKind == JsonValueKind.Number ? ct.GetDouble() : 0.03;
                            session.Start(kind, hwnd, mon, fps, maxW, maxH, changedOnly, heartbeatMs, changeThreshold);
                            break;
                        }
                        case "credit":
                        {
                            int n = root.TryGetProperty("count", out var nEl) && nEl.ValueKind == JsonValueKind.Number ? nEl.GetInt32() : 1;
                            session.AddCredits(n);
                            break;
                        }
                        case "set_fps":
                        {
                            double fps = root.TryGetProperty("fps", out var f) && f.ValueKind == JsonValueKind.Number ? f.GetDouble() : 12.0;
                            session.SetFps(fps);
                            break;
                        }
                        case "ping":
                            session.EmitEvent("pong", $"ipc_version={session.ActiveIpcVersion}");
                            break;
                        case "pause":
                            session.Pause();
                            session.EmitEvent("paused");
                            break;
                        case "resume":
                            session.Resume();
                            session.EmitEvent("resumed");
                            break;
                        case "input":
                        {
                            if (inputLoop is null)
                            {
                                session.EmitEvent("error", "input_disabled");
                                break;
                            }
                            string op = root.TryGetProperty("op", out var opEl) && opEl.ValueKind == JsonValueKind.String
                                ? (opEl.GetString() ?? "")
                                : "";
                            int x = root.TryGetProperty("x", out var xEl) && xEl.ValueKind == JsonValueKind.Number ? xEl.GetInt32() : 0;
                            int y = root.TryGetProperty("y", out var yEl) && yEl.ValueKind == JsonValueKind.Number ? yEl.GetInt32() : 0;
                            int dy = root.TryGetProperty("dy", out var dyEl) && dyEl.ValueKind == JsonValueKind.Number ? dyEl.GetInt32() : 0;
                            ushort vk = root.TryGetProperty("vk", out var vkEl) && vkEl.ValueKind == JsonValueKind.Number ? (ushort)Math.Clamp(vkEl.GetInt32(), 0, 255) : (ushort)0;
                            string btn = root.TryGetProperty("button", out var bEl) && bEl.ValueKind == JsonValueKind.String ? (bEl.GetString() ?? "left") : "left";
                            int count = root.TryGetProperty("count", out var cntEl) && cntEl.ValueKind == JsonValueKind.Number ? cntEl.GetInt32() : 1;
                            string text = root.TryGetProperty("text", out var tEl) && tEl.ValueKind == JsonValueKind.String ? (tEl.GetString() ?? "") : "";
                            bool queued = inputLoop.TryEnqueue(new InputCommand(op, x, y, dy, vk, btn, count, text));
                            if (!queued)
                                session.EmitEvent("input_error", "queue_full");
                            break;
                        }
                        case "release_all":
                            if (inputLoop is not null)
                                inputLoop.ReleaseAll("cmd");
                            else
                                session.EmitEvent("released_all", "reason=input_disabled;keys=0;buttons=0");
                            break;
                        case "stop":
                            inputLoop?.ReleaseAll("stop");
                            session.Stop();
                            session.EmitEvent("stopped");
                            return 0;
                        default:
                            session.EmitEvent("error", $"unknown_cmd:{cmd}");
                            break;
                    }
                }
                catch (Exception cmdEx)
                {
                    session.EmitEvent("error", $"bad_command:{cmd}:{cmdEx.GetType().Name}");
                }
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"AeroCaptureBridge fatal: {ex.GetType().Name}: {ex.Message}");
            return 1;
        }
        finally
        {
            inputLoop?.ReleaseAll("eof");
            session.Stop();
        }
        return 0;
    }
}
