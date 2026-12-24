using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace AeroLauncher;

internal static class Program
{
    private const string DefaultWhisperPrompt =
        "Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open Notepad, Open Explorer, " +
        "screenshot, brightness 50%, volume 60%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo.";

    private const int AttachParentProcess = -1;
    private const uint MbIconError = 0x00000010;

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int MessageBoxW(IntPtr hWnd, string lpText, string lpCaption, uint uType);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AttachConsole(int dwProcessId);

    [STAThread]
    private static int Main(string[] args)
    {
        string baseDir = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
        string aeroHome = ResolveAeroHome();
        string appDir = ResolveAppDir(baseDir);

        bool appMode = args.Length == 0 ||
                       (args.Length == 1 && args[0].Equals("--app", StringComparison.OrdinalIgnoreCase)) ||
                       (args.Length == 1 && args[0].Equals("--no-voice", StringComparison.OrdinalIgnoreCase));
        bool startupMode = args.Length == 1 && args[0].Equals("--startup", StringComparison.OrdinalIgnoreCase);

        if (!appMode && !startupMode)
        {
            AttachConsole(AttachParentProcess);
        }

        string entryFile = appMode
            ? Path.Combine(appDir, "local_agent", "desktop_app.py")
            : Path.Combine(appDir, "local_agent", "runner.py");
        if (!File.Exists(entryFile))
        {
            ShowError(
                $"Could not find {Path.GetFileName(entryFile)} under:\n{appDir}\n\n" +
                "Keep Aero.exe inside the Aero folder (next to local_agent\\ or app\\local_agent\\).",
                headless: appMode || startupMode);
            return 1;
        }

        string pythonExe = ResolvePython(baseDir, appDir, aeroHome, windowless: appMode || startupMode);
        if (string.IsNullOrWhiteSpace(pythonExe))
        {
            ShowError(
                $"Python environment not found.\nChecked runtime\\python, {aeroHome}\\.venv, {aeroHome}\\voice-venv, .venv, and PATH.\n\n" +
                "Run install.ps1 first to set up Aero.",
                headless: appMode || startupMode);
            return 1;
        }

        var psi = new ProcessStartInfo
        {
            FileName = pythonExe,
            WorkingDirectory = appDir,
            UseShellExecute = false,
            CreateNoWindow = appMode || startupMode,
        };
        ApplyEnvironment(psi, baseDir, appDir, aeroHome);

        if (appMode)
        {
            psi.ArgumentList.Add("-m");
            psi.ArgumentList.Add("local_agent.desktop_app");
            foreach (string arg in args)
            {
                if (!arg.Equals("--app", StringComparison.OrdinalIgnoreCase))
                {
                    psi.ArgumentList.Add(arg);
                }
            }
        }
        else if (startupMode)
        {
            psi.ArgumentList.Add("-m");
            psi.ArgumentList.Add("local_agent.runner");
            psi.ArgumentList.Add("--ensure-servers");
            psi.ArgumentList.Add("--standby");
            psi.ArgumentList.Add("--no-menu");
            psi.ArgumentList.Add("--startup");
        }
        else
        {
            psi.ArgumentList.Add("-m");
            psi.ArgumentList.Add("local_agent.runner");
            psi.ArgumentList.Add("--ensure-servers");
            foreach (string arg in args)
            {
                psi.ArgumentList.Add(arg);
            }
        }

        try
        {
            using Process? proc = Process.Start(psi);
            if (proc is null)
            {
                ShowError("Failed to start Aero process.", headless: appMode || startupMode);
                return 1;
            }
            if (!appMode && !startupMode)
            {
                proc.WaitForExit();
                return proc.ExitCode;
            }
            return 0;
        }
        catch (Win32Exception ex)
        {
            ShowError($"Unable to launch '{pythonExe}': {ex.Message}", headless: appMode || startupMode);
            return 1;
        }
    }

    private static void ShowError(string message, bool headless)
    {
        if (headless)
        {
            try
            {
                MessageBoxW(IntPtr.Zero, message, "Aero", MbIconError);
                return;
            }
            catch
            {
                // Fall through to stderr below.
            }
        }
        Console.Error.WriteLine($"[Aero] {message}");
    }

    private static string ResolveAeroHome()
    {
        string? envHome = Environment.GetEnvironmentVariable("AERO_HOME");
        if (!string.IsNullOrWhiteSpace(envHome))
        {
            return Path.TrimEndingDirectorySeparator(envHome.Trim());
        }
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".aero");
    }

    private static string ResolveAppDir(string baseDir)
    {
        string nestedApp = Path.Combine(baseDir, "app");
        if (File.Exists(Path.Combine(nestedApp, "local_agent", "runner.py")))
        {
            return nestedApp;
        }
        return baseDir;
    }

    private static string ResolvePython(string baseDir, string appDir, string aeroHome, bool windowless)
    {
        string preferred = windowless ? "pythonw.exe" : "python.exe";
        string fallback = "python.exe";
        string[] dirs =
        [
            Path.Combine(baseDir, "runtime", "python"),
            Path.Combine(aeroHome, ".venv", "Scripts"),
            Path.Combine(aeroHome, "voice-venv", "Scripts"),
            Path.Combine(baseDir, ".venv", "Scripts"),
            Path.Combine(appDir, ".venv", "Scripts"),
        ];

        foreach (string dir in dirs)
        {
            string p1 = Path.Combine(dir, preferred);
            if (File.Exists(p1)) return p1;
            string p2 = Path.Combine(dir, fallback);
            if (File.Exists(p2)) return p2;
        }

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                string p1 = Path.Combine(dir, preferred);
                if (File.Exists(p1)) return p1;
                string p2 = Path.Combine(dir, fallback);
                if (File.Exists(p2)) return p2;
            }
        }
        return string.Empty;
    }

    private static void ApplyEnvironment(ProcessStartInfo psi, string baseDir, string appDir, string aeroHome)
    {
        psi.Environment["AERO_HOME"] = aeroHome;
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        psi.Environment["AERO_APP_DIR"] = appDir + Path.DirectorySeparatorChar;

        string existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? string.Empty;
        psi.Environment["PYTHONPATH"] = string.IsNullOrEmpty(existingPyPath)
            ? appDir
            : $"{appDir}{Path.PathSeparator}{existingPyPath}";

        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("AERO_WAKE_ENGINE")))
        {
            string wakeDir = Path.Combine(aeroHome, "wake");
            bool hasSherpa = Directory.Exists(wakeDir) && (
                Directory.EnumerateFiles(wakeDir, "tokens.txt", SearchOption.AllDirectories).Any() ||
                Directory.EnumerateFiles(wakeDir, "*.onnx", SearchOption.AllDirectories).Any()
            );
            psi.Environment["AERO_WAKE_ENGINE"] = hasSherpa ? "sherpa" : "legacy";
        }

        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("AERO_WHISPER_MODEL")))
        {
            bool hasSmallQ5 =
                File.Exists(Path.Combine(aeroHome, "models", "ggml-small-q5_1.bin")) ||
                File.Exists(Path.Combine(aeroHome, "whisper", "ggml-small-q5_1.bin")) ||
                File.Exists(Path.Combine(baseDir, "models", "ggml-small-q5_1.bin"));
            psi.Environment["AERO_WHISPER_MODEL"] = hasSmallQ5 ? "small-q5_1" : "base";
        }

        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("WHISPER_PROMPT")))
        {
            psi.Environment["WHISPER_PROMPT"] = DefaultWhisperPrompt;
        }
    }
}
