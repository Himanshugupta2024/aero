using System.Buffers;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Vortice.Direct3D;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Windows.Graphics;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.DirectX.Direct3D11;
using WinRT;

namespace AeroCaptureBridge;

internal sealed class WgcSession : IDisposable
{
    public const int IpcVersion = 3;
    public const int DefaultIpcVersion = 2;
    public const string BridgeVersion = "3.0.0";
    private const uint MonitorInfoPrimary = 0x00000001;
    private static readonly Guid GraphicsCaptureItemIid = new("79C3F95B-31F7-4EC2-A464-632EF5D30760");
    private static readonly Guid D3D11Texture2DIid = new("6F15AAF2-D208-4E89-9AB4-489535D34F9C");
    private static readonly byte[] Magic = [(byte)'A', (byte)'W', (byte)'G', (byte)'C'];

    [ComImport]
    [Guid("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IGraphicsCaptureItemInterop
    {
        IntPtr CreateForWindow(IntPtr window, [In] ref Guid iid);
        IntPtr CreateForMonitor(IntPtr monitor, [In] ref Guid iid);
    }

    [ComImport]
    [Guid("A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDirect3DDxgiInterfaceAccess
    {
        IntPtr GetInterface([In] ref Guid iid);
    }

    [DllImport("d3d11.dll", EntryPoint = "CreateDirect3D11DeviceFromDXGIDevice")]
    private static extern int CreateDirect3D11DeviceFromDXGIDevice(IntPtr dxgiDevice, out IntPtr graphicsDevice);

    [DllImport("user32.dll")]
    private static extern bool IsWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromPoint(POINT pt, uint dwFlags);

    [DllImport("user32.dll")]
    private static extern bool EnumDisplayMonitors(IntPtr hdc, IntPtr lprcClip, MonitorEnumProc lpfnEnum, IntPtr dwData);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern bool GetMonitorInfoW(IntPtr hMonitor, ref MONITORINFO lpmi);

    private delegate bool MonitorEnumProc(IntPtr hMonitor, IntPtr hdcMonitor, IntPtr lprcMonitor, IntPtr dwData);

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MONITORINFO
    {
        public int cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }

    private readonly Stream _stdout;
    private readonly object _writeLock = new();
    private readonly object _stateLock = new();
    private readonly object _lifecycleLock = new();
    private readonly long _qpcFreq = Stopwatch.Frequency;

    private ID3D11Device? _d3dDevice;
    private ID3D11DeviceContext? _d3dContext;
    private IDirect3DDevice? _winrtDevice;
    private GraphicsCaptureItem? _item;
    private Direct3D11CaptureFramePool? _pool;
    private GraphicsCaptureSession? _session;
    private ID3D11Texture2D? _staging;
    private int _stagingW;
    private int _stagingH;
    private SizeInt32 _lastSize;

    private long _seq;
    private long _droppedNative;
    private long _lastEmitQpc;
    private int _credits = 2;
    private double _fps = 12.0;
    private int _maxWidth = 1280;
    private int _maxHeight = 1280;
    private bool _usedWarp;
    private bool _changedOnly;
    private int _heartbeatMs = 2000;
    private double _changeThreshold = 0.03;
    private int _activeIpcVersion = DefaultIpcVersion;
    private readonly FrameChangeHasher _changeHasher = new();
    private long _hwnd;
    private volatile bool _paused;
    private volatile bool _disposed;

    public WgcSession(Stream stdout)
    {
        _stdout = stdout;
    }

    public int ActiveIpcVersion => _activeIpcVersion;

    public bool IsSupported() => GraphicsCaptureSession.IsSupported();

    public void SetFps(double fps)
    {
        lock (_stateLock)
        {
            _fps = Math.Clamp(fps, 0.5, 30.0);
        }
    }

    public void AddCredits(int count)
    {
        if (count <= 0) return;
        lock (_stateLock)
        {
            _credits = Math.Min(2, _credits + count);
        }
    }

    public void Pause() => _paused = true;
    public void Resume() => _paused = false;

    public void Start(
        string kind,
        long hwnd,
        int monitorIndex,
        double fps,
        int maxWidth,
        int maxHeight = 1280,
        bool changedOnly = false,
        int heartbeatMs = 2000,
        double changeThreshold = 0.03)
    {
        Stop();
        if (!GraphicsCaptureSession.IsSupported())
        {
            EmitEvent("error", "wgc_unsupported");
            return;
        }
        SetFps(fps);
        _maxWidth = Math.Clamp(maxWidth, 160, 1920);
        _maxHeight = Math.Clamp(maxHeight, 160, 1920);
        _changedOnly = changedOnly;
        _heartbeatMs = Math.Clamp(heartbeatMs, 250, 30000);
        _changeThreshold = Math.Clamp(changeThreshold, 0.002, 0.5);
        _activeIpcVersion = changedOnly ? IpcVersion : DefaultIpcVersion;
        _changeHasher.Reset();
        _hwnd = hwnd;
        _paused = false;
        _droppedNative = 0;
        _seq = 0;
        _lastEmitQpc = 0;
        _usedWarp = false;
        lock (_stateLock) { _credits = 2; }

        try
        {
            // Try Hardware D3D11 first, falling back to WARP software adapter on driver/GPU failure.
            var hr = D3D11.D3D11CreateDevice(
                null!,
                DriverType.Hardware,
                DeviceCreationFlags.BgraSupport,
                null!,
                out _d3dDevice,
                out _d3dContext);
            if (hr.Failure || _d3dDevice is null || _d3dContext is null)
            {
                _usedWarp = true;
                hr = D3D11.D3D11CreateDevice(
                    null!,
                    DriverType.Warp,
                    DeviceCreationFlags.BgraSupport,
                    null!,
                    out _d3dDevice,
                    out _d3dContext);
            }
            if (hr.Failure || _d3dDevice is null || _d3dContext is null)
            {
                EmitEvent("error", $"d3d11_create_failed:{hr.Code}");
                Stop();
                return;
            }

            using var dxgiDevice = _d3dDevice.QueryInterface<IDXGIDevice>();
            _winrtDevice = CreateWinRTDevice(dxgiDevice.NativePointer);

            var item = CreateCaptureItem(kind, hwnd, monitorIndex);
            if (item is null)
            {
                EmitEvent("error", kind == "window" ? "invalid_hwnd" : "invalid_monitor");
                Stop();
                return;
            }
            lock (_lifecycleLock)
            {
                _item = item;
                _lastSize = item.Size;
                if (_lastSize.Width <= 0 || _lastSize.Height <= 0)
                {
                    EmitEvent("error", "empty_capture_size");
                    _item = null;
                    return;
                }
                _item.Closed += OnItemClosed;

                _pool = Direct3D11CaptureFramePool.CreateFreeThreaded(
                    _winrtDevice,
                    DirectXPixelFormat.B8G8R8A8UIntNormalized,
                    2,
                    _lastSize);
                _pool.FrameArrived += OnFrameArrived;

                _session = _pool.CreateCaptureSession(_item);
                // Keep native OS capture border intact for user visibility & consent transparency.
                TrySetCaptureBool(_session, "IsCursorCaptureEnabled", false);
                TrySetCaptureBool(_session, "IsBorderRequired", true);
                _session.StartCapture();
            }

            if (_item is null)
            {
                Stop();
                return;
            }
            EmitEvent(
                "started",
                $"size={_lastSize.Width}x{_lastSize.Height};driver={(_usedWarp ? "warp" : "hw")}",
                _lastSize.Width,
                _lastSize.Height);
        }
        catch (Exception ex)
        {
            EmitEvent("error", $"start_failed:{ex.GetType().Name}");
            Stop();
        }
    }

    private static void TrySetCaptureBool(GraphicsCaptureSession session, string propName, bool value)
    {
        try
        {
            var pi = typeof(GraphicsCaptureSession).GetProperty(propName);
            if (pi is not null && pi.CanWrite)
                pi.SetValue(session, value);
        }
        catch
        {
            // Older Windows builds omit IsBorderRequired/IsCursorCaptureEnabled.
        }
    }

    private static IDirect3DDevice CreateWinRTDevice(IntPtr dxgiDevicePtr)
    {
        IntPtr inspectable = IntPtr.Zero;
        try
        {
            int hr = CreateDirect3D11DeviceFromDXGIDevice(dxgiDevicePtr, out inspectable);
            Marshal.ThrowExceptionForHR(hr);
            return MarshalInterface<IDirect3DDevice>.FromAbi(inspectable);
        }
        finally
        {
            if (inspectable != IntPtr.Zero)
                Marshal.Release(inspectable);
        }
    }

    private static GraphicsCaptureItem? CreateCaptureItem(string kind, long hwnd, int monitorIndex)
    {
        IntPtr hTarget;
        bool isWindow = !string.Equals(kind, "monitor", StringComparison.OrdinalIgnoreCase);
        if (isWindow)
        {
            hTarget = new IntPtr(hwnd);
            if (hTarget == IntPtr.Zero || !IsWindow(hTarget))
                return null;
        }
        else
        {
            hTarget = ResolveMonitorHandle(monitorIndex);
            if (hTarget == IntPtr.Zero)
                return null;
        }

        // Resolve GraphicsCaptureItem activation factory interop via CsWinRT.
        var interop = GraphicsCaptureItem.As<IGraphicsCaptureItemInterop>();
        var iid = GraphicsCaptureItemIid;
        IntPtr itemPtr = isWindow
            ? interop.CreateForWindow(hTarget, ref iid)
            : interop.CreateForMonitor(hTarget, ref iid);
        if (itemPtr == IntPtr.Zero)
            return null;
        try
        {
            return MarshalInterface<GraphicsCaptureItem>.FromAbi(itemPtr);
        }
        finally
        {
            Marshal.Release(itemPtr);
        }
    }

    private static IntPtr ResolveMonitorHandle(int oneBasedIndex)
    {
        // Sort primary monitor first so monitor_index matches aero_core/capture/displays_win.py.
        var list = new List<(IntPtr Handle, bool Primary, int Left, int Top)>();
        EnumDisplayMonitors(IntPtr.Zero, IntPtr.Zero, (hm, _hdc, _rc, _data) =>
        {
            var mi = new MONITORINFO { cbSize = Marshal.SizeOf<MONITORINFO>() };
            bool isPrimary = false;
            int left = 0, top = 0;
            if (GetMonitorInfoW(hm, ref mi))
            {
                isPrimary = (mi.dwFlags & MonitorInfoPrimary) != 0;
                left = mi.rcMonitor.Left;
                top = mi.rcMonitor.Top;
            }
            list.Add((hm, isPrimary, left, top));
            return true;
        }, IntPtr.Zero);
        if (list.Count == 0)
            return MonitorFromPoint(new POINT { X = 0, Y = 0 }, 1);
        list.Sort((a, b) =>
        {
            int pCmp = b.Primary.CompareTo(a.Primary);
            if (pCmp != 0) return pCmp;
            int xCmp = a.Left.CompareTo(b.Left);
            return xCmp != 0 ? xCmp : a.Top.CompareTo(b.Top);
        });
        int idx = Math.Clamp(oneBasedIndex - 1, 0, list.Count - 1);
        return list[idx].Handle;
    }

    private void OnItemClosed(GraphicsCaptureItem sender, object args)
    {
        EmitEvent("target_closed", "window_or_monitor_closed");
        Stop();
    }

    private void OnFrameArrived(Direct3D11CaptureFramePool sender, object args)
    {
        if (_disposed) return;
        lock (_lifecycleLock)
        {
            if (_disposed || _pool is null || _d3dDevice is null || _d3dContext is null)
                return;
            Direct3D11CaptureFrame? frame = null;
            byte[]? pooled = null;
            try
            {
                frame = sender.TryGetNextFrame();
                if (frame is null) return;

                var contentSize = frame.ContentSize;
                bool resized = contentSize.Width != _lastSize.Width || contentSize.Height != _lastSize.Height;
                if (resized && contentSize.Width > 0 && contentSize.Height > 0 && _winrtDevice is not null)
                {
                    _lastSize = contentSize;
                    _changeHasher.Reset();
                    sender.Recreate(_winrtDevice, DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, contentSize);
                    EmitEvent("resize", $"size={contentSize.Width}x{contentSize.Height}", contentSize.Width, contentSize.Height);
                    // Skip reading the pre-recreate frame; next event carries the resized surface.
                    return;
                }

                if (_paused)
                    return;

                long nowQpc = Stopwatch.GetTimestamp();
                double intervalTicks;
                lock (_stateLock)
                {
                    intervalTicks = _qpcFreq / Math.Max(0.5, _fps);
                    if (_lastEmitQpc != 0 && (nowQpc - _lastEmitQpc) < intervalTicks)
                    {
                        _droppedNative++;
                        return;
                    }
                    if (_credits <= 0)
                    {
                        _droppedNative++;
                        return;
                    }
                    _credits--;
                    _lastEmitQpc = nowQpc;
                }

                var access = frame.Surface.As<IDirect3DDxgiInterfaceAccess>();
                var iid = D3D11Texture2DIid;
                IntPtr texPtr = access.GetInterface(ref iid);
                if (texPtr == IntPtr.Zero)
                {
                    AddCredits(1);
                    return;
                }

                using var srcTex = new ID3D11Texture2D(texPtr);
                var desc = srcTex.Description;
                if (desc.Width <= 0 || desc.Height <= 0)
                {
                    AddCredits(1);
                    return;
                }

                EnsureStagingTexture((int)desc.Width, (int)desc.Height);
                if (_staging is null)
                {
                    AddCredits(1);
                    return;
                }

                long tCopy0 = Stopwatch.GetTimestamp();
                _d3dContext.CopyResource(_staging, srcTex);
                var map = _d3dContext.Map(_staging, 0, MapMode.Read, Vortice.Direct3D11.MapFlags.None);
                long tCopy1 = Stopwatch.GetTimestamp();
                double copyMs = Math.Round(((tCopy1 - tCopy0) * 1000.0) / _qpcFreq, 3);
                double hashMs = 0.0;
                double downscaleMs = 0.0;
                int activeTiles = 0;
                bool isHeartbeat = false;
                int outW = 0, outH = 0, payloadLen = 0;
                bool skipUnchanged = false;
                try
                {
                    if (_changedOnly)
                    {
                        long tHash0 = Stopwatch.GetTimestamp();
                        var chk = _changeHasher.Evaluate(
                            map.DataPointer,
                            (int)map.RowPitch,
                            (int)desc.Width,
                            (int)desc.Height,
                            nowQpc,
                            _qpcFreq,
                            _changeThreshold,
                            _heartbeatMs);
                        long tHash1 = Stopwatch.GetTimestamp();
                        hashMs = Math.Round(((tHash1 - tHash0) * 1000.0) / _qpcFreq, 3);
                        activeTiles = chk.ActiveTiles;
                        isHeartbeat = chk.IsHeartbeat;
                        if (!chk.ShouldEmit)
                            skipUnchanged = true;
                    }

                    if (!skipUnchanged)
                    {
                        long tDs0 = Stopwatch.GetTimestamp();
                        (pooled, payloadLen, outW, outH) = DownscaleToRgbPooled(
                            map.DataPointer, (int)map.RowPitch, (int)desc.Width, (int)desc.Height, _maxWidth, _maxHeight);
                        long tDs1 = Stopwatch.GetTimestamp();
                        downscaleMs = Math.Round(((tDs1 - tDs0) * 1000.0) / _qpcFreq, 3);
                    }
                }
                finally
                {
                    _d3dContext.Unmap(_staging, 0);
                }

                long seq = Interlocked.Increment(ref _seq);
                double tsMs = (nowQpc * 1000.0) / _qpcFreq;
                if (skipUnchanged)
                {
                    // Header-only unchanged notification does not consume a Python frame credit.
                    AddCredits(1);
                    var evHdr = new
                    {
                        type = "event",
                        ipc_version = _activeIpcVersion,
                        ev = "frame_unchanged",
                        seq,
                        ts_qpc_ms = Math.Round(tsMs, 2),
                        copy_ms = copyMs,
                        hash_ms = hashMs,
                        used_warp = _usedWarp,
                        active_tiles = 0,
                        dropped_native = Interlocked.Read(ref _droppedNative),
                    };
                    WritePacket(evHdr, ReadOnlySpan<byte>.Empty);
                    return;
                }

                var header = new
                {
                    type = "frame",
                    ipc_version = _activeIpcVersion,
                    seq,
                    ts_qpc_ms = Math.Round(tsMs, 2),
                    width = outW,
                    height = outH,
                    fmt = "rgb24",
                    hwnd = _hwnd,
                    resize = resized,
                    heartbeat = isHeartbeat,
                    active_tiles = activeTiles,
                    copy_ms = copyMs,
                    hash_ms = hashMs,
                    downscale_ms = downscaleMs,
                    used_warp = _usedWarp,
                    dropped_native = Interlocked.Read(ref _droppedNative),
                };
                WritePacket(header, pooled!.AsSpan(0, payloadLen));
            }
            catch (Exception ex)
            {
                EmitEvent("error", $"frame_err:{ex.GetType().Name}");
                AddCredits(1);
            }
            finally
            {
                if (pooled is not null)
                    ArrayPool<byte>.Shared.Return(pooled);
                frame?.Dispose();
            }
        }
    }

    private void EnsureStagingTexture(int w, int h)
    {
        if (_staging is not null && _stagingW == w && _stagingH == h)
            return;
        _staging?.Dispose();
        _staging = null;
        if (_d3dDevice is null) return;
        var td = new Texture2DDescription
        {
            Width = (uint)w,
            Height = (uint)h,
            MipLevels = 1,
            ArraySize = 1,
            Format = Format.B8G8R8A8_UNorm,
            SampleDescription = new SampleDescription(1, 0),
            Usage = ResourceUsage.Staging,
            BindFlags = BindFlags.None,
            CPUAccessFlags = CpuAccessFlags.Read,
        };
        _staging = _d3dDevice.CreateTexture2D(td);
        _stagingW = w;
        _stagingH = h;
    }

    private static unsafe (byte[] Rgb, int Length, int OutW, int OutH) DownscaleToRgbPooled(
        IntPtr srcBase, int rowPitch, int srcW, int srcH, int maxWidth, int maxHeight)
    {
        // Fit within both maxWidth and maxHeight so tall portrait windows never exceed pipe cap.
        double scale = 1.0;
        if (srcW > maxWidth)
            scale = Math.Min(scale, maxWidth / (double)srcW);
        if (srcH > maxHeight)
            scale = Math.Min(scale, maxHeight / (double)srcH);
        int outW = Math.Max(2, (int)Math.Round(srcW * scale));
        int outH = Math.Max(2, (int)Math.Round(srcH * scale));
        int len = outW * outH * 3;
        byte[] rgb = ArrayPool<byte>.Shared.Rent(len);
        byte* basePtr = (byte*)srcBase.ToPointer();
        int dstIdx = 0;
        if (outW == srcW && outH == srcH)
        {
            for (int y = 0; y < outH; y++)
            {
                byte* row = basePtr + (y * rowPitch);
                for (int x = 0; x < outW; x++)
                {
                    byte* px = row + (x * 4); // BGRA8
                    rgb[dstIdx++] = px[2]; // R
                    rgb[dstIdx++] = px[1]; // G
                    rgb[dstIdx++] = px[0]; // B
                }
            }
            return (rgb, len, outW, outH);
        }

        // Center-aligned bilinear downscale for sharper text/UI icons than nearest-neighbor.
        double scaleX = srcW / (double)outW;
        double scaleY = srcH / (double)outH;
        int maxX = srcW - 1;
        int maxY = srcH - 1;
        for (int y = 0; y < outH; y++)
        {
            double fy = (y + 0.5) * scaleY - 0.5;
            if (fy < 0.0) fy = 0.0;
            else if (fy > maxY) fy = maxY;
            int y0 = (int)fy;
            int y1 = y0 < maxY ? y0 + 1 : y0;
            double wy1 = fy - y0;
            double wy0 = 1.0 - wy1;
            byte* row0 = basePtr + (y0 * rowPitch);
            byte* row1 = basePtr + (y1 * rowPitch);
            for (int x = 0; x < outW; x++)
            {
                double fx = (x + 0.5) * scaleX - 0.5;
                if (fx < 0.0) fx = 0.0;
                else if (fx > maxX) fx = maxX;
                int x0 = (int)fx;
                int x1 = x0 < maxX ? x0 + 1 : x0;
                double wx1 = fx - x0;
                double wx0 = 1.0 - wx1;

                byte* p00 = row0 + (x0 * 4);
                byte* p10 = row0 + (x1 * 4);
                byte* p01 = row1 + (x0 * 4);
                byte* p11 = row1 + (x1 * 4);

                double w00 = wx0 * wy0;
                double w10 = wx1 * wy0;
                double w01 = wx0 * wy1;
                double w11 = wx1 * wy1;

                rgb[dstIdx++] = (byte)Math.Clamp((int)Math.Round(p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11), 0, 255); // R
                rgb[dstIdx++] = (byte)Math.Clamp((int)Math.Round(p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11), 0, 255); // G
                rgb[dstIdx++] = (byte)Math.Clamp((int)Math.Round(p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11), 0, 255); // B
            }
        }
        return (rgb, len, outW, outH);
    }

    public void EmitEvent(string ev, string detail = "", int width = 0, int height = 0)
    {
        var header = new
        {
            type = "event",
            ipc_version = _activeIpcVersion,
            ev,
            detail,
            width,
            height,
            dropped_native = Interlocked.Read(ref _droppedNative),
        };
        WritePacket(header, ReadOnlySpan<byte>.Empty);
    }

    private void WritePacket(object headerObj, ReadOnlySpan<byte> payload)
    {
        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
        byte[] lenBytes = BitConverter.GetBytes(headerBytes.Length);
        byte[] payLenBytes = BitConverter.GetBytes(payload.Length);
        lock (_writeLock)
        {
            if (_disposed) return;
            _stdout.Write(Magic);
            _stdout.Write(lenBytes);
            _stdout.Write(payLenBytes);
            _stdout.Write(headerBytes);
            if (payload.Length > 0)
                _stdout.Write(payload);
            _stdout.Flush();
        }
    }

    public void Stop()
    {
        lock (_lifecycleLock)
        {
            if (_item is not null)
            {
                _item.Closed -= OnItemClosed;
                _item = null;
            }
            if (_pool is not null)
            {
                _pool.FrameArrived -= OnFrameArrived;
            }
            try { _session?.Dispose(); } catch { }
            _session = null;
            try { _pool?.Dispose(); } catch { }
            _pool = null;
            try { _staging?.Dispose(); } catch { }
            _staging = null;
            _stagingW = 0;
            _stagingH = 0;
            _winrtDevice = null;
            try { _d3dContext?.Dispose(); } catch { }
            _d3dContext = null;
            try { _d3dDevice?.Dispose(); } catch { }
            _d3dDevice = null;
        }
    }

    public void Dispose()
    {
        _disposed = true;
        Stop();
    }
}
