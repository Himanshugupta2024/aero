using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace AeroCaptureBridge;

internal sealed record InputCommand(
    string Op,
    int X = 0,
    int Y = 0,
    int Dy = 0,
    ushort Vk = 0,
    string Button = "left",
    int Count = 1,
    string Text = "");

/// <summary>
/// Isolated single-thread Win32 SendInput worker decoupled from WGC frame callbacks.
/// Bounded queue prevents blocking capture; Dispose/EOF/stop unconditionally calls ReleaseAll().
/// Constructed ONLY when AeroCaptureBridge is explicitly started with --enable-input.
/// </summary>
internal sealed class InputLoop : IDisposable
{
    private const int QueueCapacity = 64;
    private const int MaxUnicodeChars = 512;

    private const uint InputMouse = 0;
    private const uint InputKeyboard = 1;
    private const uint MouseEventMove = 0x0001;
    private const uint MouseEventLeftDown = 0x0002;
    private const uint MouseEventLeftUp = 0x0004;
    private const uint MouseEventRightDown = 0x0008;
    private const uint MouseEventRightUp = 0x0010;
    private const uint MouseEventMiddleDown = 0x0020;
    private const uint MouseEventMiddleUp = 0x0040;
    private const uint MouseEventWheel = 0x0800;
    private const uint MouseEventAbsolute = 0x8000;
    private const uint MouseEventVirtualDesk = 0x4000;

    private const uint KeyEventKeyUp = 0x0002;
    private const uint KeyEventUnicode = 0x0004;

    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    [StructLayout(LayoutKind.Sequential)]
    private struct INPUT
    {
        public uint type;
        public InputUnion U;
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct InputUnion
    {
        [FieldOffset(0)] public MOUSEINPUT mi;
        [FieldOffset(0)] public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MOUSEINPUT
    {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct KEYBDINPUT
    {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [DllImport("user32.dll", SetLastError = true)]
    private static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    private readonly BlockingCollection<InputCommand> _queue = new(QueueCapacity);
    private readonly HashSet<ushort> _heldKeys = new();
    private readonly HashSet<string> _heldButtons = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _heldLock = new();
    private readonly Action<string, string> _emitEvent;
    private readonly Thread _worker;
    private volatile bool _disposed;

    public InputLoop(Action<string, string> emitEvent)
    {
        _emitEvent = emitEvent;
        _worker = new Thread(WorkerLoop)
        {
            Name = "aero-native-input",
            IsBackground = true,
        };
        _worker.Start();
    }

    public bool TryEnqueue(InputCommand cmd)
    {
        if (_disposed || _queue.IsAddingCompleted)
            return false;
        try
        {
            return _queue.TryAdd(cmd);
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    public int QueueDepth => _queue.Count;

    private void WorkerLoop()
    {
        try
        {
            foreach (var cmd in _queue.GetConsumingEnumerable())
            {
                if (_disposed)
                    break;
                try
                {
                    Execute(cmd);
                }
                catch (Exception ex)
                {
                    _emitEvent("input_error", $"{cmd.Op}:{ex.GetType().Name}");
                    ReleaseAll("input_error_failsafe");
                }
            }
        }
        finally
        {
            ReleaseAll("worker_exit");
        }
    }

    private void Execute(InputCommand cmd)
    {
        switch (cmd.Op.ToLowerInvariant())
        {
            case "move":
                SendMove(cmd.X, cmd.Y);
                break;
            case "click":
                if (cmd.X != 0 || cmd.Y != 0)
                    SendMove(cmd.X, cmd.Y);
                int clicks = Math.Clamp(cmd.Count, 1, 3);
                for (int i = 0; i < clicks; i++)
                    SendClick(cmd.Button);
                break;
            case "scroll":
                SendScroll(cmd.Dy);
                break;
            case "key_down":
                if (cmd.Vk is > 0 and < 255)
                {
                    lock (_heldLock) { _heldKeys.Add(cmd.Vk); }
                    SendKey(cmd.Vk, keyUp: false);
                }
                break;
            case "key_up":
                if (cmd.Vk is > 0 and < 255)
                {
                    SendKey(cmd.Vk, keyUp: true);
                    lock (_heldLock) { _heldKeys.Remove(cmd.Vk); }
                }
                break;
            case "unicode_text":
                SendUnicodeText(cmd.Text);
                break;
            case "release_all":
                ReleaseAll("explicit");
                break;
            default:
                _emitEvent("input_error", $"unsupported_op:{cmd.Op}");
                break;
        }
    }

    private static void SendMove(int x, int y)
    {
        int vx = GetSystemMetrics(SmXVirtualScreen);
        int vy = GetSystemMetrics(SmYVirtualScreen);
        int vw = Math.Max(1, GetSystemMetrics(SmCxVirtualScreen) - 1);
        int vh = Math.Max(1, GetSystemMetrics(SmCyVirtualScreen) - 1);
        int nx = (int)Math.Clamp(((x - vx) * 65535.0) / vw, 0, 65535);
        int ny = (int)Math.Clamp(((y - vy) * 65535.0) / vh, 0, 65535);
        var inp = new INPUT
        {
            type = InputMouse,
            U = new InputUnion
            {
                mi = new MOUSEINPUT
                {
                    dx = nx,
                    dy = ny,
                    dwFlags = MouseEventMove | MouseEventAbsolute | MouseEventVirtualDesk,
                },
            },
        };
        SendInput(1, [inp], Marshal.SizeOf<INPUT>());
    }

    private void SendClick(string button)
    {
        (uint downFlag, uint upFlag, string key) = button.ToLowerInvariant() switch
        {
            "right" => (MouseEventRightDown, MouseEventRightUp, "right"),
            "middle" => (MouseEventMiddleDown, MouseEventMiddleUp, "middle"),
            _ => (MouseEventLeftDown, MouseEventLeftUp, "left"),
        };
        lock (_heldLock) { _heldButtons.Add(key); }
        var down = new INPUT { type = InputMouse, U = new InputUnion { mi = new MOUSEINPUT { dwFlags = downFlag } } };
        var up = new INPUT { type = InputMouse, U = new InputUnion { mi = new MOUSEINPUT { dwFlags = upFlag } } };
        SendInput(1, [down], Marshal.SizeOf<INPUT>());
        SendInput(1, [up], Marshal.SizeOf<INPUT>());
        lock (_heldLock) { _heldButtons.Remove(key); }
    }

    private static void SendScroll(int dy)
    {
        int clamped = Math.Clamp(dy, -2400, 2400);
        var inp = new INPUT
        {
            type = InputMouse,
            U = new InputUnion { mi = new MOUSEINPUT { mouseData = unchecked((uint)clamped), dwFlags = MouseEventWheel } },
        };
        SendInput(1, [inp], Marshal.SizeOf<INPUT>());
    }

    private static void SendKey(ushort vk, bool keyUp)
    {
        var inp = new INPUT
        {
            type = InputKeyboard,
            U = new InputUnion
            {
                ki = new KEYBDINPUT
                {
                    wVk = vk,
                    dwFlags = keyUp ? KeyEventKeyUp : 0,
                },
            },
        };
        SendInput(1, [inp], Marshal.SizeOf<INPUT>());
    }

    private static void SendUnicodeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return;
        string clipped = text.Length > MaxUnicodeChars ? text[..MaxUnicodeChars] : text;
        var inputs = new INPUT[clipped.Length * 2];
        int idx = 0;
        foreach (char ch in clipped)
        {
            inputs[idx++] = new INPUT
            {
                type = InputKeyboard,
                U = new InputUnion { ki = new KEYBDINPUT { wScan = ch, dwFlags = KeyEventUnicode } },
            };
            inputs[idx++] = new INPUT
            {
                type = InputKeyboard,
                U = new InputUnion { ki = new KEYBDINPUT { wScan = ch, dwFlags = KeyEventUnicode | KeyEventKeyUp } },
            };
        }
        SendInput((uint)inputs.Length, inputs, Marshal.SizeOf<INPUT>());
    }

    public void ReleaseAll(string reason = "manual")
    {
        ushort[] keys;
        string[] btns;
        lock (_heldLock)
        {
            keys = _heldKeys.ToArray();
            btns = _heldButtons.ToArray();
            _heldKeys.Clear();
            _heldButtons.Clear();
        }
        foreach (ushort vk in keys)
        {
            try { SendKey(vk, keyUp: true); } catch { }
        }
        foreach (string b in btns)
        {
            uint upFlag = b.ToLowerInvariant() switch
            {
                "right" => MouseEventRightUp,
                "middle" => MouseEventMiddleUp,
                _ => MouseEventLeftUp,
            };
            try
            {
                var up = new INPUT { type = InputMouse, U = new InputUnion { mi = new MOUSEINPUT { dwFlags = upFlag } } };
                SendInput(1, [up], Marshal.SizeOf<INPUT>());
            }
            catch { }
        }
        _emitEvent("released_all", $"reason={reason};keys={keys.Length};buttons={btns.Length}");
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        try { _queue.CompleteAdding(); } catch { }
        try { _worker.Join(TimeSpan.FromMilliseconds(500)); } catch { }
        ReleaseAll("dispose");
        try { _queue.Dispose(); } catch { }
    }
}
