using System.Text.Json;

namespace AeroCaptureBridge;

internal static class Program
{
    private static int Main()
    {
        // Strictly local anonymous-pipe IPC (zero network ports, zero disk frame persistence).
        using var stdout = Console.OpenStandardOutput();
        using var stdin = new StreamReader(Console.OpenStandardInput());
        using var session = new WgcSession(stdout);

        session.EmitEvent("ready", $"wgc_supported={session.IsSupported()}");

        try
        {
            while (stdin.ReadLine() is { } line)
            {
                if (string.IsNullOrWhiteSpace(line))
                    continue;
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                string cmd = root.TryGetProperty("cmd", out var c) ? (c.GetString() ?? "").ToLowerInvariant() : "";
                switch (cmd)
                {
                    case "start":
                    {
                        string kind = root.TryGetProperty("kind", out var k) ? (k.GetString() ?? "window") : "window";
                        long hwnd = root.TryGetProperty("hwnd", out var h) ? h.GetInt64() : 0;
                        int mon = root.TryGetProperty("monitor_index", out var m) ? m.GetInt32() : 1;
                        double fps = root.TryGetProperty("fps", out var f) ? f.GetDouble() : 12.0;
                        int maxW = root.TryGetProperty("max_width", out var mw) ? mw.GetInt32() : 1280;
                        session.Start(kind, hwnd, mon, fps, maxW);
                        break;
                    }
                    case "credit":
                    {
                        int n = root.TryGetProperty("count", out var nEl) ? nEl.GetInt32() : 1;
                        session.AddCredits(n);
                        break;
                    }
                    case "set_fps":
                    {
                        double fps = root.TryGetProperty("fps", out var f) ? f.GetDouble() : 12.0;
                        session.SetFps(fps);
                        break;
                    }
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
