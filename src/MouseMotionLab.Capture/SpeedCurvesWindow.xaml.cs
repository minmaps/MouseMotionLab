using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using MouseMotionLab.Capture.Interop;
using MouseMotionLab.Core.Analysis;
using MouseMotionLab.Core.Data;

namespace MouseMotionLab.Capture;

public partial class SpeedCurvesWindow : Window
{
    private const double PlotLeft = 78;
    private const double PlotTop = 36;
    private const double PlotRight = 36;
    private const double PlotBottom = 52;

    private static readonly Color MeanColor = Color.FromRgb(62, 226, 184);
    private static readonly Color MaxColor = Color.FromRgb(246, 193, 90);
    private static readonly Color MinColor = Color.FromRgb(91, 164, 255);

    private readonly DatasetRepository _repository;
    private readonly DatasetWriteQueue? _writeQueue;
    private readonly CancellationTokenSource _lifetime = new();
    private SpeedCurveSummary? _summary;
    private double _currentAxisMaximum = 1d;
    private bool _loading;
    private bool _reloadRequested;
    private bool _closed;

    public SpeedCurvesWindow(DatasetRepository repository, DatasetWriteQueue? writeQueue = null)
    {
        _repository = repository;
        _writeQueue = writeQueue;
        InitializeComponent();
        Loaded += async (_, _) => await RefreshAsync();
    }

    private void Window_SourceInitialized(object? sender, EventArgs e)
    {
        DwmWindowHelper.ApplyDarkFrame(this, roundedCorners: true);
        UpdateMaximizedChromePadding();
    }

    private void Window_StateChanged(object? sender, EventArgs e) =>
        UpdateMaximizedChromePadding();

    private void UpdateMaximizedChromePadding()
    {
        if (OuterChromeContainer is null || MaximizeGlyphPath is null)
        {
            return;
        }

        var isMaximized = WindowState == WindowState.Maximized;
        OuterChromeContainer.Margin = isMaximized ? new Thickness(7) : new Thickness(0);
        MaximizeGlyphPath.Data = (Geometry)FindResource(isMaximized ? "IconRestore" : "IconMaximize");
        MaximizeRestoreButton.ToolTip = isMaximized ? "Restaurer" : "Agrandir";
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void MaximizeRestore_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void CloseWindow_Click(object sender, RoutedEventArgs e) => Close();

    public async Task RefreshAsync()
    {
        if (_closed)
        {
            return;
        }

        if (_loading)
        {
            _reloadRequested = true;
            return;
        }

        _loading = true;
        RefreshButton.IsEnabled = false;
        var cancellationToken = _lifetime.Token;
        try
        {
            do
            {
                _reloadRequested = false;
                DatasetSummaryText.Text = "Chargement des essais acceptés…";
                if (_writeQueue is not null)
                {
                    await _writeQueue.FlushAsync(cancellationToken);
                }

                var summary = await Task.Run(
                    () => _repository.GetSpeedCurvesAsync(cancellationToken), cancellationToken);
                if (_closed)
                {
                    return;
                }

                _summary = summary;
                UpdateKpis(summary);
                DatasetSummaryText.Text = summary.TrialCount == 0
                    ? "Aucun essai accepté exploitable dans le dataset."
                    : $"{summary.TrialCount:N0} essais · 101 points · mise à jour auto";
                if (summary.SkippedTrialCount > 0)
                {
                    DatasetSummaryText.Text += $" · {summary.SkippedTrialCount:N0} ignorés";
                }

                ResetReadout();
                DrawChart();
            }
            while (_reloadRequested && !_closed);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // Closing the window cancels an ongoing dataset scan.
        }
        catch (Exception exception)
        {
            if (!_closed)
            {
                _summary = null;
                DatasetSummaryText.Text = $"Lecture des données impossible : {exception.Message}";
                DrawChart();
            }
        }
        finally
        {
            _loading = false;
            if (!_closed)
            {
                RefreshButton.IsEnabled = true;
            }
        }
    }

    private void UpdateKpis(SpeedCurveSummary summary)
    {
        TrialCountKpiText.Text = summary.TrialCount.ToString("N0", CultureInfo.CurrentCulture);
        if (summary.Points is { Count: > 0 } points)
        {
            var peakMean = points.Max(point => point.MeanMillimetersPerSecond);
            var peakMax = points.Max(point => point.MaximumMillimetersPerSecond);
            PeakMeanKpiText.Text = $"{FormatSpeed(peakMean)} mm/s";
            PeakMaxKpiText.Text = $"{FormatSpeed(peakMax)} mm/s";
        }
        else
        {
            PeakMeanKpiText.Text = "—";
            PeakMaxKpiText.Text = "—";
        }
    }

    private async void Refresh_Click(object sender, RoutedEventArgs e) => await RefreshAsync();

    private void Chart_SizeChanged(object sender, SizeChangedEventArgs e) => DrawChart();

    private void Scale_Changed(object sender, RoutedEventArgs e) => DrawChart();

    private void DrawChart()
    {
        SpeedChartCanvas.Children.Clear();
        HoverOverlayCanvas.Children.Clear();

        var plotWidth = SpeedChartCanvas.ActualWidth - PlotLeft - PlotRight;
        var plotHeight = SpeedChartCanvas.ActualHeight - PlotTop - PlotBottom;
        if (plotWidth <= 0 || plotHeight <= 0)
        {
            return;
        }

        var points = _summary?.Points;
        var maximum = points is { Count: > 0 }
            ? points.Max(point => point.MaximumMillimetersPerSecond)
            : 0d;
        _currentAxisMaximum = maximum > 0 ? maximum * 1.08 : 1d;
        var logarithmic = LogScaleCheckBox.IsChecked == true;
        var muted = (Brush)FindResource("MutedTextBrush");
        var monoFont = (FontFamily)FindResource("MonoFontFamily");
        var gridBrush = new SolidColorBrush(Color.FromArgb(140, 32, 48, 68));
        var axisBrush = new SolidColorBrush(Color.FromRgb(46, 68, 94));

        AddLabel("Vitesse (mm/s)", PlotLeft, 10, muted, monoFont, 11);

        for (var tick = 0; tick <= 5; tick++)
        {
            var x = PlotLeft + plotWidth * tick / 5d;
            var y = PlotTop + plotHeight * (1d - tick / 5d);
            AddLine(x, PlotTop, x, PlotTop + plotHeight, tick == 0 ? axisBrush : gridBrush, dashed: tick > 0);
            AddLine(PlotLeft, y, PlotLeft + plotWidth, y, tick == 0 ? axisBrush : gridBrush, dashed: tick > 0);

            var xTickLabel = new TextBlock
            {
                Text = $"{tick * 20} %",
                Foreground = muted,
                FontFamily = monoFont,
                FontSize = 11,
                Width = 46,
                TextAlignment = TextAlignment.Center,
                IsHitTestVisible = false
            };
            Canvas.SetLeft(xTickLabel, x - 23);
            Canvas.SetTop(xTickLabel, PlotTop + plotHeight + 10);
            SpeedChartCanvas.Children.Add(xTickLabel);
            var label = new TextBlock
            {
                Text = FormatSpeed(logarithmic
                    ? Math.Exp(Math.Log(1d + _currentAxisMaximum) * tick / 5d) - 1d
                    : _currentAxisMaximum * tick / 5d),
                Foreground = muted,
                FontFamily = monoFont,
                FontSize = 11,
                Width = PlotLeft - 14,
                TextAlignment = TextAlignment.Right
            };
            Canvas.SetLeft(label, 0);
            Canvas.SetTop(label, y - 8);
            SpeedChartCanvas.Children.Add(label);
        }

        AddLabel(
            "Progression normalisée (% de la durée)",
            PlotLeft + plotWidth / 2d - 120,
            PlotTop + plotHeight + 31,
            muted,
            (FontFamily)FindResource("UiFontFamily"),
            11.5);

        if (points is not { Count: > 0 })
        {
            AddLabel("Aucune courbe disponible", PlotLeft + 24, PlotTop + plotHeight / 2d - 10, muted, (FontFamily)FindResource("UiFontFamily"), 13);
            return;
        }

        // 1. Subtle Min-Max distribution envelope band
        var bandPoints = new PointCollection();
        for (var i = 0; i < points.Count; i++)
        {
            bandPoints.Add(MapPoint(points[i].ProgressPercent, points[i].MaximumMillimetersPerSecond, plotWidth, plotHeight, logarithmic));
        }

        for (var i = points.Count - 1; i >= 0; i--)
        {
            bandPoints.Add(MapPoint(points[i].ProgressPercent, points[i].MinimumMillimetersPerSecond, plotWidth, plotHeight, logarithmic));
        }

        SpeedChartCanvas.Children.Add(new Polygon
        {
            Points = bandPoints,
            Fill = new SolidColorBrush(Color.FromArgb(20, 246, 193, 90)),
            IsHitTestVisible = false
        });

        // 2. Soft gradient area fill under the Mean curve
        var areaPoints = new PointCollection
        {
            new(PlotLeft, PlotTop + plotHeight)
        };
        foreach (var point in points)
        {
            areaPoints.Add(MapPoint(point.ProgressPercent, point.MeanMillimetersPerSecond, plotWidth, plotHeight, logarithmic));
        }

        areaPoints.Add(new Point(PlotLeft + plotWidth, PlotTop + plotHeight));
        SpeedChartCanvas.Children.Add(new Polygon
        {
            Points = areaPoints,
            Fill = new LinearGradientBrush(
                Color.FromArgb(62, MeanColor.R, MeanColor.G, MeanColor.B),
                Color.FromArgb(3, MeanColor.R, MeanColor.G, MeanColor.B),
                new Point(0, 0),
                new Point(0, 1)),
            IsHitTestVisible = false
        });

        // 3. Curves: Max, Mean (bold), Min (dashed)
        AddCurve(points, point => point.MaximumMillimetersPerSecond, MaxColor, 1.8, plotWidth, plotHeight, logarithmic);
        AddCurve(points, point => point.MinimumMillimetersPerSecond, MinColor, 1.8, plotWidth, plotHeight, logarithmic, dashed: true);
        AddCurve(points, point => point.MeanMillimetersPerSecond, MeanColor, 2.8, plotWidth, plotHeight, logarithmic);
    }

    private Point MapPoint(double progressPercent, double speed, double plotWidth, double plotHeight, bool logarithmic)
    {
        var normalized = logarithmic
            ? Math.Log(1d + Math.Max(0d, speed)) / Math.Log(1d + _currentAxisMaximum)
            : Math.Max(0d, speed) / _currentAxisMaximum;
        return new Point(
            PlotLeft + plotWidth * progressPercent / 100d,
            PlotTop + plotHeight * (1d - Math.Clamp(normalized, 0d, 1d)));
    }

    private void AddCurve(
        IReadOnlyList<SpeedCurvePoint> points,
        Func<SpeedCurvePoint, double> selectSpeed,
        Color color,
        double thickness,
        double plotWidth,
        double plotHeight,
        bool logarithmic,
        bool dashed = false)
    {
        var curve = new Polyline
        {
            Stroke = new SolidColorBrush(color),
            StrokeThickness = thickness,
            StrokeLineJoin = PenLineJoin.Round,
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round,
            IsHitTestVisible = false,
            Points = new PointCollection(points.Select(point =>
                MapPoint(point.ProgressPercent, selectSpeed(point), plotWidth, plotHeight, logarithmic)))
        };
        if (dashed)
        {
            curve.StrokeDashArray = new DoubleCollection { 5, 3 };
        }

        SpeedChartCanvas.Children.Add(curve);
    }

    private void AddLine(double x1, double y1, double x2, double y2, Brush brush, bool dashed = false)
    {
        var line = new Line
        {
            X1 = x1,
            Y1 = y1,
            X2 = x2,
            Y2 = y2,
            Stroke = brush,
            StrokeThickness = 1,
            IsHitTestVisible = false
        };
        if (dashed)
        {
            line.StrokeDashArray = new DoubleCollection { 3, 4 };
        }

        SpeedChartCanvas.Children.Add(line);
    }

    private void AddLabel(string text, double x, double y, Brush brush, FontFamily fontFamily, double fontSize)
    {
        var label = new TextBlock
        {
            Text = text,
            Foreground = brush,
            FontFamily = fontFamily,
            FontSize = fontSize,
            IsHitTestVisible = false
        };
        Canvas.SetLeft(label, x);
        Canvas.SetTop(label, y);
        SpeedChartCanvas.Children.Add(label);
    }

    private void Chart_MouseMove(object sender, MouseEventArgs e)
    {
        if (_summary?.Points is not { Count: > 0 } points)
        {
            return;
        }

        var plotWidth = SpeedChartCanvas.ActualWidth - PlotLeft - PlotRight;
        var plotHeight = SpeedChartCanvas.ActualHeight - PlotTop - PlotBottom;
        var position = e.GetPosition(SpeedChartCanvas);
        if (plotWidth <= 0 || plotHeight <= 0 ||
            position.X < PlotLeft || position.X > PlotLeft + plotWidth ||
            position.Y < PlotTop || position.Y > PlotTop + plotHeight)
        {
            Chart_MouseLeave(sender, e);
            return;
        }

        var index = (int)Math.Round((position.X - PlotLeft) / plotWidth * (points.Count - 1));
        var point = points[Math.Clamp(index, 0, points.Count - 1)];
        var logarithmic = LogScaleCheckBox.IsChecked == true;

        var meanPt = MapPoint(point.ProgressPercent, point.MeanMillimetersPerSecond, plotWidth, plotHeight, logarithmic);
        var maxPt = MapPoint(point.ProgressPercent, point.MaximumMillimetersPerSecond, plotWidth, plotHeight, logarithmic);
        var minPt = MapPoint(point.ProgressPercent, point.MinimumMillimetersPerSecond, plotWidth, plotHeight, logarithmic);

        HoverOverlayCanvas.Children.Clear();
        HoverOverlayCanvas.Children.Add(new Line
        {
            X1 = meanPt.X,
            Y1 = PlotTop,
            X2 = meanPt.X,
            Y2 = PlotTop + plotHeight,
            Stroke = new SolidColorBrush(Color.FromArgb(145, 160, 190, 220)),
            StrokeThickness = 1,
            StrokeDashArray = new DoubleCollection { 4, 3 }
        });

        AddHoverDot(maxPt, MaxColor, 7);
        AddHoverDot(minPt, MinColor, 7);
        AddHoverDot(meanPt, MeanColor, 9);

        CursorReadoutText.Foreground = (Brush)FindResource("TextBrush");
        CursorReadoutText.Text = $"t = {point.ProgressPercent:0}%   │   " +
            $"Moyenne : {FormatSpeed(point.MeanMillimetersPerSecond)} mm/s   │   " +
            $"Max : {FormatSpeed(point.MaximumMillimetersPerSecond)} mm/s   │   " +
            $"Min : {FormatSpeed(point.MinimumMillimetersPerSecond)} mm/s";
    }

    private void AddHoverDot(Point point, Color color, double diameter)
    {
        var dot = new Ellipse
        {
            Width = diameter,
            Height = diameter,
            Fill = new SolidColorBrush(color),
            Stroke = new SolidColorBrush(Color.FromRgb(10, 16, 24)),
            StrokeThickness = 1.6
        };
        Canvas.SetLeft(dot, point.X - diameter / 2d);
        Canvas.SetTop(dot, point.Y - diameter / 2d);
        HoverOverlayCanvas.Children.Add(dot);
    }

    private void Chart_MouseLeave(object sender, MouseEventArgs e)
    {
        HoverOverlayCanvas.Children.Clear();
        ResetReadout();
    }

    private void ResetReadout()
    {
        CursorReadoutText.Foreground = (Brush)FindResource("SecondaryTextBrush");
        CursorReadoutText.Text = "Survole le graphique pour inspecter les vitesses en mm/s.";
    }

    private static string FormatSpeed(double speed) =>
        speed.ToString(speed >= 10_000 ? "0.##E+0" : "0.#", CultureInfo.CurrentCulture);

    protected override void OnClosed(EventArgs e)
    {
        _closed = true;
        _lifetime.Cancel();
        _lifetime.Dispose();
        base.OnClosed(e);
    }
}
