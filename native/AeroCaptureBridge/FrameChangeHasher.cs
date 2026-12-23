namespace AeroCaptureBridge;

internal readonly record struct ChangeCheckResult(
    bool ShouldEmit,
    bool IsHeartbeat,
    bool IsReset,
    int ActiveTiles,
    double MaxTileDelta);

/// <summary>
/// Stride-sampled 8x5 BGRA luma tile hasher run directly on the mapped D3D11 staging buffer
/// before CPU RGB downscaling or pipe transmission. Guarantees emit on first frame, resize,
/// localized tile delta, or periodic heartbeat timeout.
/// </summary>
internal sealed class FrameChangeHasher
{
    public const int GridCols = 8;
    public const int GridRows = 5;
    public const int TileCount = GridCols * GridRows;
    private const int SamplesPerAxis = 4;

    private readonly double[] _prevMean = new double[TileCount];
    private readonly double[] _prevEdge = new double[TileCount];
    private readonly double[] _currMean = new double[TileCount];
    private readonly double[] _currEdge = new double[TileCount];
    private bool _hasBaseline;
    private int _lastW;
    private int _lastH;
    private long _lastFullEmitQpc;

    public void Reset()
    {
        _hasBaseline = false;
        _lastW = 0;
        _lastH = 0;
        _lastFullEmitQpc = 0;
        Array.Clear(_prevMean);
        Array.Clear(_prevEdge);
    }

    public unsafe ChangeCheckResult Evaluate(
        IntPtr srcBase,
        int rowPitch,
        int width,
        int height,
        long nowQpc,
        long qpcFreq,
        double changeThreshold,
        int heartbeatMs)
    {
        if (width <= 0 || height <= 0 || srcBase == IntPtr.Zero || rowPitch < width * 4)
            return new ChangeCheckResult(true, false, true, TileCount, 1.0);

        double threshold = Math.Clamp(changeThreshold, 0.002, 0.5);
        double maxPixelTrigger = Math.Min(1.0, threshold * 2.5);
        bool reset = !_hasBaseline || width != _lastW || height != _lastH;
        bool heartbeat = !reset
            && heartbeatMs > 0
            && _lastFullEmitQpc > 0
            && ((nowQpc - _lastFullEmitQpc) * 1000.0 / qpcFreq) >= heartbeatMs;

        byte* basePtr = (byte*)srcBase.ToPointer();
        int activeTiles = 0;
        double worstDelta = 0.0;

        for (int ty = 0; ty < GridRows; ty++)
        {
            int yStart = (ty * height) / GridRows;
            int yEnd = Math.Max(yStart + 1, ((ty + 1) * height) / GridRows);
            int ySpan = yEnd - yStart;

            for (int tx = 0; tx < GridCols; tx++)
            {
                int xStart = (tx * width) / GridCols;
                int xEnd = Math.Max(xStart + 1, ((tx + 1) * width) / GridCols);
                int xSpan = xEnd - xStart;

                double sumLuma = 0.0;
                double sumOdd = 0.0;
                int count = 0;
                int oddCount = 0;

                for (int sy = 0; sy < SamplesPerAxis; sy++)
                {
                    int py = yStart + ((sy * ySpan) / SamplesPerAxis);
                    if (py >= height) py = height - 1;
                    byte* row = basePtr + (py * rowPitch);
                    for (int sx = 0; sx < SamplesPerAxis; sx++)
                    {
                        int px = xStart + ((sx * xSpan) / SamplesPerAxis);
                        if (px >= width) px = width - 1;
                        byte* p = row + (px * 4); // BGRA8
                        double luma = (0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]) / 255.0;
                        sumLuma += luma;
                        count++;
                        if (((sx + sy) & 1) == 1)
                        {
                            sumOdd += luma;
                            oddCount++;
                        }
                    }
                }

                int idx = ty * GridCols + tx;
                double mean = count > 0 ? sumLuma / count : 0.0;
                double edge = oddCount > 0 ? sumOdd / oddCount : mean;

                if (!reset)
                {
                    double meanDelta = Math.Abs(mean - _prevMean[idx]);
                    double edgeDelta = Math.Abs(edge - _prevEdge[idx]);
                    double tileDelta = Math.Max(meanDelta, edgeDelta * 0.75);
                    if (tileDelta > worstDelta)
                        worstDelta = tileDelta;
                    if (meanDelta >= threshold || edgeDelta >= maxPixelTrigger)
                        activeTiles++;
                }

                _currMean[idx] = mean;
                _currEdge[idx] = edge;
            }
        }

        if (reset)
        {
            Array.Copy(_currMean, _prevMean, TileCount);
            Array.Copy(_currEdge, _prevEdge, TileCount);
            _hasBaseline = true;
            _lastW = width;
            _lastH = height;
            _lastFullEmitQpc = nowQpc;
            return new ChangeCheckResult(true, false, true, TileCount, 1.0);
        }

        if (activeTiles > 0 || heartbeat)
        {
            Array.Copy(_currMean, _prevMean, TileCount);
            Array.Copy(_currEdge, _prevEdge, TileCount);
            _lastFullEmitQpc = nowQpc;
            return new ChangeCheckResult(true, heartbeat && activeTiles == 0, false, activeTiles, worstDelta);
        }

        return new ChangeCheckResult(false, false, false, 0, worstDelta);
    }
}
