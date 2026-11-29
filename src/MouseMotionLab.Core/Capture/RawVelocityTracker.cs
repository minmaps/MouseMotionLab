namespace MouseMotionLab.Core.Capture;

/// <summary>
/// Tracks recent raw mouse deltas over a short sliding window so chained trials
/// can record the hand's true initial velocity in physical units (mm/s).
/// </summary>
public sealed class RawVelocityTracker
{
    private readonly object _gate = new();
    private readonly long _qpcFrequency;
    private readonly long _windowTicks;
    private readonly Queue<Sample> _samples = new(64);

    public RawVelocityTracker(long qpcFrequency, double windowMilliseconds = 25d)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(qpcFrequency);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(windowMilliseconds);
        _qpcFrequency = qpcFrequency;
        _windowTicks = Math.Max(1L, (long)Math.Round(qpcFrequency * windowMilliseconds / 1_000d));
    }

    public void Record(long qpcTicks, int dx, int dy)
    {
        lock (_gate)
        {
            if (dx != 0 || dy != 0)
            {
                _samples.Enqueue(new Sample(qpcTicks, dx, dy));
            }

            PruneUnsafe(qpcTicks);
        }
    }

    public (double VxMmPerSec, double VyMmPerSec) EstimateMillimetersPerSecond(long nowQpc, int dpi)
    {
        if (dpi <= 0)
        {
            return (0d, 0d);
        }

        lock (_gate)
        {
            PruneUnsafe(nowQpc);
            if (_samples.Count == 0)
            {
                return (0d, 0d);
            }

            var sumDx = 0d;
            var sumDy = 0d;
            foreach (var sample in _samples)
            {
                sumDx += sample.Dx;
                sumDy += sample.Dy;
            }

            var windowSeconds = (double)_windowTicks / _qpcFrequency;
            var mmPerCount = 25.4d / dpi;
            return (sumDx * mmPerCount / windowSeconds, sumDy * mmPerCount / windowSeconds);
        }
    }

    public void Reset()
    {
        lock (_gate)
        {
            _samples.Clear();
        }
    }

    private void PruneUnsafe(long nowQpc)
    {
        var cutoff = nowQpc - _windowTicks;
        while (_samples.Count > 0 && _samples.Peek().QpcTicks < cutoff)
        {
            _samples.Dequeue();
        }
    }

    private readonly record struct Sample(long QpcTicks, int Dx, int Dy);
}
