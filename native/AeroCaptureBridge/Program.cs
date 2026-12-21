using System.Text.Json;

namespace AeroCaptureBridge;

internal static class Program
{
    private const int MaxCommandLineChars = 16384;

    private static int Main()
    {
        // Strictly local anonymous-pipe IPC (zero network ports, zero disk frame persistence).
        using var stdout = Console.OpenStandardOutput();
        using var stdin = new StreamReader(Console.OpenStandardInput());
        using var session = new WgcSession(stdout);

        session.EmitEvent(
            "ready",
            $"ipc_version={WgcSession.IpcVersion};bridge_version={WgcSession.BridgeVersion};wgc_supported={session.IsSupported()}");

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
                            session.Start(kind, hwnd, mon, fps, maxW, maxH);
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
                            session.EmitEvent("pong", $"ipc_version={WgcSession.IpcVersion}");
                            break;
                        case "pause":
                            session.Pause();
                            session.EmitEvent("paused");
                            break;
                        case "resume":
                            session.Resume();
                            session.EmitEvent("resumed");
                            break;
                        case "stop":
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
            session.Stop();
        }
        return 0;
    }
}
