using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Shell;
using System.Windows.Threading;
using Microsoft.Win32;
using MouseMotionLab.Capture.Interop;
using MouseMotionLab.Capture.Services;
using MouseMotionLab.Core.Capture;
using MouseMotionLab.Core.Contracts;
using MouseMotionLab.Core.Data;
using MouseMotionLab.Core.Domain;
using MouseMotionLab.Core.Training;
using OpenTK.Mathematics;

namespace MouseMotionLab.Capture;

using Path = System.IO.Path;

public partial class MainWindow : Window
{
    private static readonly SolidColorBrush HitFeedbackBrush = new(Color.FromRgb(62, 226, 184));
    private static readonly SolidColorBrush MissFeedbackBrush = new(Color.FromRgb(255, 98, 117));
    private static readonly SolidColorBrush IdleStateBrush = new(Color.FromRgb(101, 123, 150));
    private static readonly SolidColorBrush LockedStateBrush = new(Color.FromRgb(91, 164, 255));
    private static readonly SolidColorBrush ArmedStateBrush = new(Color.FromRgb(246, 193, 90));
    private static readonly SolidColorBrush RecordingStateBrush = new(Color.FromRgb(62, 226, 184));
    private static readonly SolidColorBrush SecondaryTextSolidBrush = new(Color.FromRgb(155, 176, 201));

    private static readonly Vector3 GlCrosshairIdleColor = new(0.92f, 0.96f, 1.0f);
    private static readonly Vector3 GlCrosshairArmedColor = new(1.0f, 0.81f, 0.45f);
    private static readonly Vector3 GlCrosshairRecordingColor = new(0.31f, 0.84f, 0.70f);
    private static readonly Vector3 GlCrosshairHoverColor = new(1.0f, 0.91f, 0.51f);

    private readonly string _repositoryRoot;
    private readonly DatasetRepository _repository;
    private readonly RawInputCaptureService _rawInput;
    private readonly FlickCaptureStateMachine _captureState;
    private readonly RawVelocityTracker _velocityTracker;
    private readonly TrainingExerciseEngine _exerciseEngine = new();
    private readonly TrajectoryGeneratorClient _generator;
    private readonly ColabExportClient _colabExporter;
    private readonly FirstPersonLookController _lookController = new();
    private readonly OpenGlTrainingSceneRenderer _sceneRenderer = new();
    private readonly ArmingShortcutStore _armingShortcutStore = new();
    private readonly SelectedDeviceStore _selectedDeviceStore = new();
    private readonly CancellationTokenSource _windowLifetime = new();

    private ArmingShortcut _armingShortcut = ArmingShortcut.Default;
    private string? _preferredDeviceId;
    private long _lastSelectedMovementQpc;
    private bool _refreshingDevices;
    private bool _choosingArmingShortcut;
    private bool _armingInProgress;
    private bool _exportingColab;
    private bool _mergingDatasets;
    private string? _lastColabBundlePath;
    private long _captureArmedQpc;
    private PendingTrialContext _pendingContext = PendingTrialContext.Empty;
    private int _cachedDpi = 800;
    private double _cachedDegreesPerCount =
        MouseSensitivity.CmPer360ToDegreesPerCount(MouseSensitivity.DefaultCmPer360, 800);
    private double _cachedVerticalFovDegrees = CameraFov.DefaultVerticalFovDegrees;

    private readonly DispatcherTimer _visualTimer;
    private readonly List<(Guid Id, int Dx, int Dy)> _coverageEndpoints = new();
    private DatasetWriteQueue? _writeQueue;
    private SpeedCurvesWindow? _speedCurvesWindow;
    private CursorConfinementLease? _cursorLease;
    private CaptureProfile? _profile;
    private CaptureSession? _session;
    private string? _profileSignature;
    private Guid? _lastTrialId;
    private int _trialOrdinal;

    // Lock-free hit pulse timing for the dedicated high-FPS OpenGL thread
    private long _hitPulseStartTimestamp;
    private int _hitPulseWasHit;

    // Shared replay & trajectory state synchronized safely with the dedicated OpenGL thread
    private readonly object _replayGate = new();
    private readonly List<Vector3> _sharedTrajectoryDirections = new();
    private readonly List<Vector3> _renderTrajectoryCache = new();
    private double _activeTrialStartYaw;
    private double _activeTrialStartPitch;
    private int _trajectoryVersion;
    private int _renderTrajectoryVersion = -1;
    private TrajectoryResult? _activeReplay;
    private Stopwatch? _replayStopwatch;
    private long _replayScheduledMicroseconds;
    private int _replayIndex;
    private double _replayDegreesPerCount;

    // Reusable per-frame lists exclusively owned by the dedicated OpenGL render thread (zero alloc!)
    private readonly List<SceneTargetSnapshot> _renderTargetsBuffer = new(12);
    private readonly List<HitBurstSnapshot> _renderBurstsBuffer = new(16);

    private bool _initialized;
    private volatile bool _closing;
    private int _mouseLookActive;
    private string? _mouseLookDeviceId;
    private bool _isFullScreen;
    private WindowState _windowStateBeforeFullScreen;
    private WindowStyle _windowStyleBeforeFullScreen;
    private ResizeMode _resizeModeBeforeFullScreen;
    private bool _topmostBeforeFullScreen;

    public MainWindow()
    {
        InitializeComponent();
        _repositoryRoot = FindRepositoryRoot();
        _armingShortcut = _armingShortcutStore.Load();
        _repository = new DatasetRepository(Path.Combine(_repositoryRoot, "data", "mousemotion.db"));
        _rawInput = new RawInputCaptureService();
        _captureState = new FlickCaptureStateMachine(_rawInput.QpcFrequency);
        _velocityTracker = new RawVelocityTracker(_rawInput.QpcFrequency, windowMilliseconds: 25d);
        _generator = new TrajectoryGeneratorClient(_repositoryRoot);
        _colabExporter = new ColabExportClient(_repositoryRoot);
        _visualTimer = new DispatcherTimer(DispatcherPriority.Background)
        {
            Interval = TimeSpan.FromMilliseconds(100)
        };
        _visualTimer.Tick += VisualTimer_Tick;

        GameViewport.RenderFrame = RenderThread_OnFrame;
        GameViewport.ViewportClicked += GameViewport_ViewportClicked;
        GameViewport.RenderError += GameViewport_RenderError;

        ExerciseComboBox.ItemsSource = TrainingExerciseDefinition.Presets;
        ExerciseComboBox.SelectedIndex = 0;
        ApplySelectedExerciseConfiguration();
        ApplySelectedFpsCap();
        UpdateArmingShortcutUi();
        UpdateCalibrationReadout();

        _rawInput.PacketHandlerAsync = RawInput_PacketReceivedAsync;
        _rawInput.PacketDropped += RawInput_PacketDropped;
        _rawInput.DevicesChanged += RawInput_DevicesChanged;
        _rawInput.IgnoredMouseMovement += RawInput_IgnoredMouseMovement;
        _rawInput.ServiceError += RawInput_ServiceError;
        GenerationModeComboBox.SelectionChanged += GenerationModeComboBox_SelectionChanged;
        Loaded += MainWindow_Loaded;
        Deactivated += MainWindow_Deactivated;
        CoverageCanvas.SizeChanged += CoverageCanvas_SizeChanged;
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

        if (_isFullScreen)
        {
            OuterChromeContainer.Margin = new Thickness(0);
            return;
        }

        var isMaximized = WindowState == WindowState.Maximized;
        OuterChromeContainer.Margin = isMaximized ? new Thickness(7) : new Thickness(0);
        MaximizeGlyphPath.Data = (Geometry)FindResource(isMaximized ? "IconRestore" : "IconMaximize");
        MaximizeRestoreButton.ToolTip = isMaximized ? "Restaurer" : "Agrandir";
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState.Minimized;

    private void MaximizeRestore_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void CloseWindow_Click(object sender, RoutedEventArgs e) => Close();

    private void HeaderHardware_Click(object sender, RoutedEventArgs e)
    {
        TabHardwareRadio.IsChecked = true;
    }

    private void InspectorTab_Checked(object sender, RoutedEventArgs e)
    {
        if (TrainingTabPanel is null || SandboxTabPanel is null || HardwareTabPanel is null)
        {
            return;
        }

        TrainingTabPanel.Visibility = TabTrainingRadio.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        SandboxTabPanel.Visibility = TabSandboxRadio.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        HardwareTabPanel.Visibility = TabHardwareRadio.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;

        if (TrainingTabPanel.Visibility == Visibility.Visible)
        {
            _ = Dispatcher.BeginInvoke(DrawCoverage, DispatcherPriority.Loaded);
        }
    }

    private void VectorPreset_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string tag })
        {
            return;
        }

        var parts = tag.Split(',');
        if (parts.Length == 2)
        {
            GenerateDxTextBox.Text = parts[0].Trim();
            GenerateDyTextBox.Text = parts[1].Trim();
        }
    }

    private void RandomSeed_Click(object sender, RoutedEventArgs e)
    {
        var seed = Random.Shared.Next(1, 999_999);
        GenerateSeedTextBox.Text = seed.ToString(CultureInfo.InvariantCulture);
    }

    private void BrowseArtifact_Click(object sender, RoutedEventArgs e)
    {
        ReleaseMouseLook();
        var initialDir = ResolveArtifactDirectory(ArtifactPathTextBox.Text.Trim());
        if (!Directory.Exists(initialDir))
        {
            initialDir = Path.Combine(_repositoryRoot, "artifacts");
        }

        var dialog = new OpenFolderDialog
        {
            Title = "Sélectionner le dossier d’artefact du modèle",
            InitialDirectory = Directory.Exists(initialDir) ? initialDir : _repositoryRoot
        };

        if (dialog.ShowDialog(this) == true && !string.IsNullOrWhiteSpace(dialog.FolderName))
        {
            var selected = dialog.FolderName;
            if (selected.StartsWith(_repositoryRoot, StringComparison.OrdinalIgnoreCase))
            {
                var relative = Path.GetRelativePath(_repositoryRoot, selected);
                ArtifactPathTextBox.Text = relative.Replace('\\', '/');
            }
            else
            {
                ArtifactPathTextBox.Text = selected;
            }

            UpdateGenerationModeHint();
        }
    }

    private void ArtifactPathTextBox_TextChanged(object sender, TextChangedEventArgs e) =>
        UpdateGenerationModeHint();

    private void FovPreset_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string tag } && FovTextBox is not null)
        {
            FovTextBox.Text = tag.Trim();
        }
    }

    private void SensorCalibration_Changed(object sender, TextChangedEventArgs e)
    {
        UpdateCalibrationReadout();
        if (_initialized && _captureState.Lifecycle == CaptureLifecycle.Idle && !_exerciseEngine.IsActive)
        {
            RefreshCachedSensitivity();
        }
    }

    private void PollingComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e) =>
        UpdateCalibrationReadout();

    private void UpdateCalibrationReadout()
    {
        if (DpiTextBox is null || CmPer360TextBox is null || FovTextBox is null || PollingComboBox is null)
        {
            return;
        }

        var dpi = ParseIntegerOrDefault(DpiTextBox.Text, 800);
        var cmPer360 = ParseDoubleOrDefault(CmPer360TextBox.Text, double.NaN);
        var horizontalFov = ParseDoubleOrDefault(FovTextBox.Text, double.NaN);
        var polling = (PollingComboBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "1000";
        var validCmPer360 = double.IsFinite(cmPer360) &&
            cmPer360 >= MouseSensitivity.MinCmPer360 &&
            cmPer360 <= MouseSensitivity.MaxCmPer360;
        var validFov = double.IsFinite(horizontalFov) &&
            horizontalFov >= CameraFov.MinHorizontalFovDegrees &&
            horizontalFov <= CameraFov.MaxHorizontalFovDegrees;

        if (HeaderSensorText is not null)
        {
            var cmSegment = validCmPer360
                ? string.Create(CultureInfo.InvariantCulture, $" · {cmPer360:0.##} cm/360°")
                : string.Empty;
            var fovSegment = validFov
                ? string.Create(CultureInfo.InvariantCulture, $" · FOV {horizontalFov:0.##}°")
                : string.Empty;
            HeaderSensorText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"{dpi} DPI · {polling} Hz{cmSegment}{fovSegment}");
        }

        if (ComputedDegPerMmText is not null && ComputedDegPerCountText is not null)
        {
            if (dpi >= 100 && validCmPer360)
            {
                var degPerMm = MouseSensitivity.CmPer360ToDegreesPerMillimeter(cmPer360);
                var degPerCount = MouseSensitivity.CmPer360ToDegreesPerCount(cmPer360, dpi);
                ComputedDegPerMmText.Text = string.Create(CultureInfo.InvariantCulture, $"{degPerMm:F2} °/mm");
                ComputedDegPerCountText.Text = string.Create(CultureInfo.InvariantCulture, $"{degPerCount:F4} °/ct");
            }
            else
            {
                ComputedDegPerMmText.Text = "—";
                ComputedDegPerCountText.Text = "—";
            }
        }

        if (ComputedVerticalFovText is not null)
        {
            if (validFov)
            {
                var verticalFov = CameraFov.Horizontal16By9ToVerticalDegrees(horizontalFov);
                ComputedVerticalFovText.Text = string.Create(CultureInfo.InvariantCulture, $"{verticalFov:F2}°");
            }
            else
            {
                ComputedVerticalFovText.Text = "—";
            }
        }
    }

    private void SetStateIndicator(Brush brush)
    {
        if (StateIndicatorDot is not null)
        {
            StateIndicatorDot.Fill = brush;
        }
    }

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        try
        {
            await _repository.InitializeAsync();
            _writeQueue = new DatasetWriteQueue(_repository);
            _writeQueue.WriteFailed += WriteQueue_WriteFailed;
            _preferredDeviceId = _selectedDeviceStore.Load()
                ?? await _repository.GetLastActiveDeviceIdAsync();
            await _rawInput.StartAsync();
            RefreshDeviceList();
            RefreshCachedSensitivity();
            UpdateCalibrationReadout();

            var previousEndpoints = await _repository.GetAcceptedEndpointsAsync();
            foreach (var endpoint in previousEndpoints.Reverse())
            {
                _coverageEndpoints.Add((Guid.Empty, endpoint.Dx, endpoint.Dy));
            }

            _exerciseEngine.SeedCoverage(
                _coverageEndpoints.Select(item => (item.Dx, item.Dy)),
                Volatile.Read(ref _cachedDegreesPerCount));
            DrawCoverage();
            await RefreshDatasetSummaryAsync();
            InitializeGenerationMode();
            _visualTimer.Start();
            _initialized = true;
            SpeedCurvesButton.IsEnabled = true;
            MergeDatasetsButton.IsEnabled = true;
            ExportColabButton.IsEnabled = true;
            ArmingShortcutButton.IsEnabled = true;
            ResetArmingShortcutButton.IsEnabled = true;
            CaptureStateText.Text = "Prêt — clique dans la scène";
            SetStateIndicator(IdleStateBrush);
            FooterStatusText.Text = $"Dataset : {Path.Combine(_repositoryRoot, "data", "mousemotion.db")}";
        }
        catch (Exception exception)
        {
            ShowError("Initialisation impossible", exception);
            CaptureStateText.Text = "Erreur d’initialisation";
            SetStateIndicator(MissFeedbackBrush);
        }
    }

    private async void Arm_Click(object sender, RoutedEventArgs e) => await ArmOrStartExerciseAsync();

    private void Cancel_Click(object sender, RoutedEventArgs e) => StopExerciseOrCancelCapture("cancelled_by_user");

    private async void Exclude_Click(object sender, RoutedEventArgs e) => await ExcludeLastAsync();

    private void RefreshDevices_Click(object sender, RoutedEventArgs e) => RefreshDeviceList();

    private void DeviceComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (DeviceComboBox.SelectedItem is RawInputDeviceDescriptor descriptor)
        {
            if (HeaderDeviceText is not null)
            {
                HeaderDeviceText.Text = descriptor.DisplayName;
            }

            if (!_refreshingDevices && !string.IsNullOrWhiteSpace(descriptor.Id))
            {
                _preferredDeviceId = descriptor.Id;
                _selectedDeviceStore.Save(descriptor.Id);
            }
        }
        else if (HeaderDeviceText is not null)
        {
            HeaderDeviceText.Text = "Aucune souris sélectionnée";
        }
    }

    private async void Generate_Click(object sender, RoutedEventArgs e) =>
        await GenerateAndReplayAsync(spawnPreviewTarget: false);

    private async void GenerateOnTarget_Click(object sender, RoutedEventArgs e) =>
        await GenerateAndReplayAsync(spawnPreviewTarget: true);

    private void FullScreen_Click(object sender, RoutedEventArgs e) => ToggleFullScreen();

    private void FpsCapComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e) =>
        ApplySelectedFpsCap();

    private void ApplySelectedFpsCap()
    {
        if (GameViewport is null || FpsCapComboBox is null)
        {
            return;
        }

        var tag = (FpsCapComboBox.SelectedItem as ComboBoxItem)?.Tag?.ToString();
        if (!int.TryParse(tag, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value))
        {
            value = 0;
        }

        if (value < 0)
        {
            GameViewport.VSyncEnabled = true;
            GameViewport.TargetFps = 0;
        }
        else
        {
            GameViewport.VSyncEnabled = false;
            GameViewport.TargetFps = value;
        }
    }

    private void ExerciseComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_exerciseEngine.IsActive || _captureState.Lifecycle != CaptureLifecycle.Idle)
        {
            StopExerciseOrCancelCapture("exercise_changed");
        }

        ApplySelectedExerciseConfiguration();
        UpdateArmingShortcutUi();
    }

    private void ExerciseOptions_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_exerciseEngine.IsActive)
        {
            ApplySelectedExerciseConfiguration();
        }
    }

    private void ApplySelectedExerciseConfiguration()
    {
        var definition = ExerciseComboBox.SelectedItem as TrainingExerciseDefinition
            ?? TrainingExerciseDefinition.Presets[0];
        var difficultyTag = (DifficultyComboBox?.SelectedItem as ComboBoxItem)?.Tag?.ToString();
        var difficulty = Enum.TryParse<ExerciseDifficulty>(difficultyTag, out var parsedDifficulty)
            ? parsedDifficulty
            : ExerciseDifficulty.Normal;
        var goalTag = (GoalModeComboBox?.SelectedItem as ComboBoxItem)?.Tag?.ToString();
        var goalMode = Enum.TryParse<ExerciseGoalMode>(goalTag, out var parsedGoal)
            ? parsedGoal
            : ExerciseGoalMode.Endless;

        _exerciseEngine.Configure(definition.TaskType, difficulty, goalMode);
        if (ExerciseDescriptionText is not null)
        {
            ExerciseDescriptionText.Text = definition.ShortDescription;
        }

        if (CaptureSubHintText is not null)
        {
            CaptureSubHintText.Text = definition.UsesAutoChaining
                ? "Exercice enchaîné : clique sur les cibles, chaque tir enregistre un essai et passe au suivant."
                : "OpenGL 4.1 natif · Raw Input pilote la caméra. Le clic gauche termine le flick armé.";
        }

        if (ExerciseHudPanel is not null && !_exerciseEngine.IsActive)
        {
            ExerciseHudPanel.Visibility = Visibility.Collapsed;
            SummaryMetricsBadge.Visibility = Visibility.Collapsed;
        }
    }

    private void ArmingShortcut_Click(object sender, RoutedEventArgs e)
    {
        if (_choosingArmingShortcut)
        {
            CancelArmingShortcutSelection();
            return;
        }

        ReleaseMouseLook();
        _choosingArmingShortcut = true;
        ArmingShortcutButton.Content = "Touche ou clic…";
        ArmingShortcutHintText.Text = "Appuie sur une touche ou clique avec le bouton souhaité · Échap pour annuler.";
        _ = ArmingShortcutButton.Focus();
    }

    private void ResetArmingShortcut_Click(object sender, RoutedEventArgs e) =>
        SaveArmingShortcut(ArmingShortcut.Default);

    private void ArmingShortcut_LostKeyboardFocus(object sender, KeyboardFocusChangedEventArgs e)
    {
        if (_choosingArmingShortcut)
        {
            CancelArmingShortcutSelection();
        }
    }

    private void CancelArmingShortcutSelection()
    {
        _choosingArmingShortcut = false;
        UpdateArmingShortcutUi();
    }

    private void SaveArmingShortcut(ArmingShortcut shortcut)
    {
        try
        {
            _armingShortcutStore.Save(shortcut);
            Volatile.Write(ref _armingShortcut, shortcut);
            _choosingArmingShortcut = false;
            UpdateArmingShortcutUi();
            FooterStatusText.Text = $"Raccourci enregistré : {_armingShortcut.DisplayName}.";
        }
        catch (Exception exception)
        {
            CancelArmingShortcutSelection();
            ShowError("Enregistrement du raccourci impossible", exception);
        }
    }

    private void UpdateArmingShortcutUi()
    {
        var isFree = _exerciseEngine.IsFreeFlickMode;
        ArmButtonLabelText.Text = isFree ? "Armer" : "Démarrer";
        ArmButtonShortcutText.Text = _armingShortcut.DisplayName;
        ArmingShortcutButton.Content = _armingShortcut.DisplayName;
        ArmingShortcutHintText.Text =
            "Clique puis appuie sur une touche ou un bouton de souris · En exercice, le clic gauche tire et enchaîne automatiquement.";
        if (IsMouseLookActive && !_exerciseEngine.IsActive && _captureState.Lifecycle == CaptureLifecycle.Idle)
        {
            var actionVerb = isFree ? "armer" : "lancer l’exercice";
            MouseLockHintText.Text = $"Souris capturée · {_armingShortcut.DisplayName} pour {actionVerb} · Échap pour libérer";
            CaptureStateText.Text = $"Vue 3D active — {_armingShortcut.DisplayName} pour {actionVerb}";
            SetStateIndicator(LockedStateBrush);
        }
    }

    private void SpeedCurves_Click(object sender, RoutedEventArgs e)
    {
        if (_speedCurvesWindow is not null)
        {
            if (_speedCurvesWindow.WindowState == WindowState.Minimized)
            {
                _speedCurvesWindow.WindowState = WindowState.Normal;
            }

            _speedCurvesWindow.Activate();
            _ = _speedCurvesWindow.RefreshAsync();
            return;
        }

        ReleaseMouseLook();
        _speedCurvesWindow = new SpeedCurvesWindow(_repository, _writeQueue) { Owner = this };
        _speedCurvesWindow.Closed += (_, _) => _speedCurvesWindow = null;
        _speedCurvesWindow.Show();
    }

    private async void MergeDatasets_Click(object sender, RoutedEventArgs e) => await MergeDatasetsAsync();

    private async Task MergeDatasetsAsync()
    {
        if (!_initialized || _closing || _mergingDatasets || _exportingColab)
        {
            return;
        }

        if (_exerciseEngine.IsActive || _captureState.Lifecycle != CaptureLifecycle.Idle)
        {
            StopExerciseOrCancelCapture("dataset_merge_started");
        }

        ReleaseMouseLook();

        var dataDirectory = Path.Combine(_repositoryRoot, "data");
        var dialog = new OpenFileDialog
        {
            Title = "Sélectionner les bases SQLite (.db) à fusionner dans mousemotion.db",
            Filter = "Bases SQLite (*.db)|*.db|Tous les fichiers (*.*)|*.*",
            Multiselect = true,
            CheckFileExists = true,
            InitialDirectory = Directory.Exists(dataDirectory) ? dataDirectory : _repositoryRoot
        };

        if (dialog.ShowDialog(this) != true || dialog.FileNames.Length == 0)
        {
            return;
        }

        _mergingDatasets = true;
        SetCaptureControlsEnabled(false);
        MergeDatasetsButtonText.Text = "Fusion en cours…";
        MergeDatasetsResultPanel.Visibility = Visibility.Visible;
        MergeDatasetsStatusText.Foreground = SecondaryTextSolidBrush;
        var selectedCount = dialog.FileNames.Length;
        var baseLabel = selectedCount > 1 ? $"{selectedCount} bases" : "1 base";
        MergeDatasetsStatusText.Text = $"Fusion de {baseLabel} dans data/mousemotion.db…";
        FooterStatusText.Text = $"Fusion de {baseLabel} SQLite en cours…";

        try
        {
            if (_writeQueue is not null)
            {
                await _writeQueue.FlushAsync(_windowLifetime.Token);
            }

            var selectedPaths = dialog.FileNames;
            var result = await Task.Run(
                () => _repository.MergeDatabasesAsync(selectedPaths, _windowLifetime.Token),
                _windowLifetime.Token);

            if (result.MergedFileCount == 0)
            {
                MergeDatasetsStatusText.Foreground = ArmedStateBrush;
                MergeDatasetsStatusText.Text =
                    "Aucune autre base sélectionnée (data/mousemotion.db est déjà la base active).";
                FooterStatusText.Text = "Fusion ignorée : sélectionne d’autres fichiers .db que mousemotion.db.";
                return;
            }

            var refreshedEndpoints = await _repository.GetAcceptedEndpointsAsync(
                cancellationToken: _windowLifetime.Token);
            _coverageEndpoints.Clear();
            foreach (var endpoint in refreshedEndpoints.Reverse())
            {
                _coverageEndpoints.Add((Guid.Empty, endpoint.Dx, endpoint.Dy));
            }

            _exerciseEngine.SeedCoverage(
                _coverageEndpoints.Select(item => (item.Dx, item.Dy)),
                Volatile.Read(ref _cachedDegreesPerCount));
            DrawCoverage();
            await RefreshDatasetSummaryAsync();
            if (_speedCurvesWindow is not null)
            {
                _ = _speedCurvesWindow.RefreshAsync();
            }

            var summaryText = FormatDatasetMergeSummary(result);
            MergeDatasetsStatusText.Foreground = result.TrialsAdded > 0 ? HitFeedbackBrush : ArmedStateBrush;
            MergeDatasetsStatusText.Text = summaryText;
            FooterStatusText.Text = $"Fusion terminée : {summaryText}";
        }
        catch (OperationCanceledException) when (_closing)
        {
            // Window is closing.
        }
        catch (Exception exception)
        {
            MergeDatasetsStatusText.Foreground = MissFeedbackBrush;
            MergeDatasetsStatusText.Text = $"Échec : {exception.Message}";
            FooterStatusText.Text = $"Fusion impossible : {exception.Message}";
            ShowError("Fusion des bases impossible", exception);
        }
        finally
        {
            _mergingDatasets = false;
            if (!_closing)
            {
                MergeDatasetsButtonText.Text = "Fusionner des bases (.db)";
                var idle = _captureState.Lifecycle == CaptureLifecycle.Idle && !_exerciseEngine.IsActive;
                SetCaptureControlsEnabled(idle);
            }
        }
    }

    private static string FormatDatasetMergeSummary(DatasetMergeResult result)
    {
        var filesLabel = result.MergedFileCount > 1
            ? $"{result.MergedFileCount} bases"
            : "1 base";
        var duplicateDetail = result.DuplicateTrialsSkipped > 0
            ? $"{result.DuplicateTrialsSkipped:N0} doublon(s) ignoré(s)"
            : string.Empty;

        if (result.TrialsAdded == 0)
        {
            return string.IsNullOrEmpty(duplicateDetail)
                ? $"{filesLabel} vérifiée(s) · aucun nouvel essai."
                : $"{filesLabel} vérifiée(s) · aucun nouvel essai ({duplicateDetail}).";
        }

        var parts = new List<string>
        {
            $"+{result.AcceptedTrialsAdded:N0} essai(s) accepté(s)"
        };
        if (result.TrialsAdded > result.AcceptedTrialsAdded)
        {
            parts.Add($"+{result.TrialsAdded:N0} au total");
        }

        if (!string.IsNullOrEmpty(duplicateDetail))
        {
            parts.Add(duplicateDetail);
        }

        var actionLabel = result.MergedFileCount > 1 ? "fusionnées" : "fusionnée";
        return $"{filesLabel} {actionLabel} · {string.Join(" · ", parts)}";
    }

    private async void ExportColab_Click(object sender, RoutedEventArgs e) => await ExportColabAsync();

    private void OpenColabFolder_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrWhiteSpace(_lastColabBundlePath))
        {
            RevealFileInExplorer(_lastColabBundlePath);
        }
    }

    private async Task ExportColabAsync()
    {
        if (!_initialized || _closing || _exportingColab || _mergingDatasets)
        {
            return;
        }

        if (_exerciseEngine.IsActive || _captureState.Lifecycle != CaptureLifecycle.Idle)
        {
            StopExerciseOrCancelCapture("colab_export_started");
        }

        ReleaseMouseLook();
        _exportingColab = true;
        ExportColabButton.IsEnabled = false;
        MergeDatasetsButton.IsEnabled = false;
        ExportColabButtonText.Text = "Export Colab en cours…";
        ColabExportResultPanel.Visibility = Visibility.Visible;
        OpenColabFolderButton.IsEnabled = false;
        ColabExportStatusText.Foreground = SecondaryTextSolidBrush;
        ColabExportStatusText.Text = "Création du snapshot SQLite et de l’archive .zip…";
        FooterStatusText.Text = "Export Colab en cours…";

        try
        {
            if (_writeQueue is not null)
            {
                await _writeQueue.FlushAsync(_windowLifetime.Token);
            }

            var result = await _colabExporter.ExportAsync(cancellationToken: _windowLifetime.Token);
            _lastColabBundlePath = result.BundlePath;
            var sizeMegabytes = result.BundleSizeBytes / (1024d * 1024d);
            var relativeBundle = result.BundlePath.StartsWith(_repositoryRoot, StringComparison.OrdinalIgnoreCase)
                ? Path.GetRelativePath(_repositoryRoot, result.BundlePath).Replace('\\', '/')
                : result.BundlePath;

            ColabExportStatusText.Foreground = HitFeedbackBrush;
            ColabExportStatusText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"Archive prête ({sizeMegabytes:F1} Mo) · {relativeBundle}");
            OpenColabFolderButton.IsEnabled = true;
            FooterStatusText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"Export Colab terminé : {relativeBundle} ({sizeMegabytes:F1} Mo) + notebook mis à jour.");

            RevealFileInExplorer(result.BundlePath);
        }
        catch (OperationCanceledException) when (_closing)
        {
            // Window is closing.
        }
        catch (Exception exception)
        {
            ColabExportStatusText.Foreground = MissFeedbackBrush;
            ColabExportStatusText.Text = $"Échec : {exception.Message}";
            OpenColabFolderButton.IsEnabled = !string.IsNullOrWhiteSpace(_lastColabBundlePath);
            FooterStatusText.Text = $"Export Colab impossible : {exception.Message}";
            ShowError("Export Colab impossible", exception);
        }
        finally
        {
            _exportingColab = false;
            if (!_closing)
            {
                ExportColabButtonText.Text = "Exporter pour Colab (.zip)";
                var idle = _captureState.Lifecycle == CaptureLifecycle.Idle && !_exerciseEngine.IsActive;
                ExportColabButton.IsEnabled = idle && _initialized && !_mergingDatasets;
                MergeDatasetsButton.IsEnabled = idle && _initialized && !_mergingDatasets;
            }
        }
    }

    private static void RevealFileInExplorer(string filePath)
    {
        try
        {
            if (File.Exists(filePath))
            {
                _ = Process.Start(new ProcessStartInfo
                {
                    FileName = "explorer.exe",
                    Arguments = $"/select,\"{filePath}\"",
                    UseShellExecute = true
                });
            }
        }
        catch
        {
            // Non-fatal shell reveal failure.
        }
    }

    private bool IsMouseLookActive => Volatile.Read(ref _mouseLookActive) != 0;

    private void GameViewport_ViewportClicked(object? sender, EventArgs e)
    {
        if (_choosingArmingShortcut)
        {
            return;
        }

        if (!IsMouseLookActive)
        {
            _ = TryAcquireMouseLook();
        }
    }

    private void GameViewport_RenderError(object? sender, Exception exception)
    {
        if (!_closing)
        {
            FooterStatusText.Text = $"Erreur OpenGL : {exception.Message}";
            ShowError("Erreur de rendu OpenGL", exception);
        }
    }

    private bool TryAcquireMouseLook(RawInputDeviceDescriptor? descriptor = null)
    {
        if (!_initialized)
        {
            return false;
        }

        descriptor ??= DeviceComboBox.SelectedItem as RawInputDeviceDescriptor;
        if (descriptor is null)
        {
            FooterStatusText.Text = "Sélectionne une souris Raw Input dans l’onglet Matériel avant d’entrer dans la scène.";
            return false;
        }

        if (IsMouseLookActive && string.Equals(
                _mouseLookDeviceId,
                descriptor.Id,
                StringComparison.OrdinalIgnoreCase))
        {
            _ = Focus();
            return true;
        }

        ReleaseMouseLook();
        try
        {
            RefreshCachedSensitivity();
            _ = Activate();
            _cursorLease = CursorConfinementLease.Acquire(GameViewport);
            Keyboard.ClearFocus();
            _ = CapturePanel.Focus();
            GameViewport.IsCursorHidden = true;
            _mouseLookDeviceId = descriptor.Id;
            _velocityTracker.Reset();
            Volatile.Write(ref _mouseLookActive, 1);
            _rawInput.SetCaptureGate(true, descriptor.Id);
            var actionVerb = _exerciseEngine.IsFreeFlickMode ? "armer" : "lancer l’exercice";
            MouseLockHintText.Text = $"Souris capturée · {_armingShortcut.DisplayName} pour {actionVerb} · Échap pour libérer";
            CaptureStateText.Text = $"Vue 3D active — {_armingShortcut.DisplayName} pour {actionVerb}";
            SetStateIndicator(LockedStateBrush);
            FooterStatusText.Text = "La caméra suit les deltas Raw Input de la souris sélectionnée.";
            return true;
        }
        catch (Exception exception)
        {
            ReleaseMouseLook();
            FooterStatusText.Text = $"Capture de la souris impossible : {exception.Message}";
            return false;
        }
    }

    private void ReleaseMouseLook()
    {
        Volatile.Write(ref _mouseLookActive, 0);
        _mouseLookDeviceId = null;
        _velocityTracker.Reset();
        _rawInput.SetCaptureGate(false, null);
        GameViewport.IsCursorHidden = false;
        _cursorLease?.Dispose();
        _cursorLease = null;
        if (!_closing)
        {
            MouseLockHintText.Text =
                "Clique dans la scène pour capturer la souris · Échap pour la libérer";
            if (!_exerciseEngine.IsActive && _captureState.Lifecycle == CaptureLifecycle.Idle)
            {
                SetStateIndicator(IdleStateBrush);
            }
        }
    }

    private void RefreshMouseLookBounds()
    {
        if (!IsMouseLookActive)
        {
            return;
        }

        try
        {
            _cursorLease?.Dispose();
            _cursorLease = CursorConfinementLease.Acquire(GameViewport);
            GameViewport.IsCursorHidden = true;
            _ = Focus();
        }
        catch (Exception exception)
        {
            ReleaseMouseLook();
            FooterStatusText.Text = $"La capture souris a été libérée : {exception.Message}";
        }
    }

    private async Task ArmOrStartExerciseAsync(long? armedQpc = null)
    {
        if (_choosingArmingShortcut)
        {
            CancelArmingShortcutSelection();
        }

        if (!_initialized || _closing || _armingInProgress || _mergingDatasets ||
            _captureState.Lifecycle != CaptureLifecycle.Idle ||
            _exerciseEngine.IsActive)
        {
            return;
        }

        _armingInProgress = true;
        SetCaptureControlsEnabled(false);
        try
        {
            var descriptor = DeviceComboBox.SelectedItem as RawInputDeviceDescriptor
                ?? throw new InvalidOperationException("Sélectionne une souris Raw Input dans l’onglet Matériel.");
            var dpi = ParseInteger(DpiTextBox.Text, "DPI", 100, 100_000);
            var pollingHz = ParseComboInteger(PollingComboBox, "polling rate", 125, 8_000);
            var cmPer360 = ParseDouble(
                CmPer360TextBox.Text,
                "sensibilité souris (cm/360°)",
                MouseSensitivity.MinCmPer360,
                MouseSensitivity.MaxCmPer360);
            var horizontalFov = ParseDouble(
                FovTextBox.Text,
                "FOV 16:9 (°)",
                CameraFov.MinHorizontalFovDegrees,
                CameraFov.MaxHorizontalFovDegrees);
            Volatile.Write(
                ref _cachedVerticalFovDegrees,
                CameraFov.Horizontal16By9ToVerticalDegrees(horizontalFov));
            var degreesPerMillimeter = MouseSensitivity.CmPer360ToDegreesPerMillimeter(cmPer360);
            await EnsureSessionAsync(descriptor, dpi, pollingHz, degreesPerMillimeter);
            if (_closing || (armedQpc.HasValue && !IsMouseLookActive))
            {
                return;
            }

            StopReplay();
            ClearTrajectoryOverlay();
            _exerciseEngine.ClearSandboxPreviewTarget();
            SummaryMetricsBadge.Visibility = Visibility.Collapsed;

            if (!IsMouseLookActive && !TryAcquireMouseLook(descriptor))
            {
                throw new InvalidOperationException("Impossible de capturer la souris dans la scène 3D.");
            }

            ApplySelectedExerciseConfiguration();
            RefreshCachedSensitivity();
            _rawInput.SetCaptureGate(true, descriptor.Id);

            var (startYaw, startPitch) = _lookController.GetOrientation();
            SetActiveTrialStartOrientation(startYaw, startPitch);
            var timestamp = armedQpc ?? _rawInput.TimestampNow();
            var (initVx, initVy) = _velocityTracker.EstimateMillimetersPerSecond(timestamp, dpi);

            if (!_exerciseEngine.IsFreeFlickMode)
            {
                _exerciseEngine.SeedCoverage(
                    _coverageEndpoints.Select(item => (item.Dx, item.Dy)),
                    Volatile.Read(ref _cachedDegreesPerCount));
                _exerciseEngine.StartRun(startYaw, startPitch);
                ExerciseHudPanel.Visibility = Visibility.Visible;
            }
            else
            {
                ExerciseHudPanel.Visibility = Visibility.Collapsed;
            }

            var definition = _exerciseEngine.CurrentDefinition;
            Volatile.Write(
                ref _pendingContext,
                new PendingTrialContext(
                    definition.TaskType,
                    _exerciseEngine.IsActive ? _exerciseEngine.CurrentRunId : null,
                    ChainIndex: 0,
                    startYaw,
                    startPitch,
                    initVx,
                    initVy));
            Volatile.Write(ref _captureArmedQpc, timestamp);
            _captureState.Arm(_session!.Id, Interlocked.Increment(ref _trialOrdinal), timestamp);
            SetCaptureControlsEnabled(false);

            if (_exerciseEngine.IsActive)
            {
                CaptureStateText.Text = $"{definition.DisplayName} — en cours";
                SetStateIndicator(RecordingStateBrush);
                FooterStatusText.Text =
                    "Enchaînement automatique actif · clique sur les cibles · Échap pour arrêter.";
            }
            else
            {
                CaptureStateText.Text = "Armé — commence le flick";
                SetStateIndicator(ArmedStateBrush);
                FooterStatusText.Text =
                    "Orientation conservée · premier delta non nul pour démarrer · clic gauche pour terminer.";
            }
        }
        catch (Exception exception)
        {
            _exerciseEngine.StopRun();
            _rawInput.SetCaptureGate(false, null);
            _ = _captureState.Cancel(_rawInput.TimestampNow(), "arm_failed");
            ReleaseMouseLook();
            ShowError("Impossible de démarrer la capture", exception);
        }
        finally
        {
            _armingInProgress = false;
            if (!_closing)
            {
                SetCaptureControlsEnabled(_captureState.Lifecycle == CaptureLifecycle.Idle && !_exerciseEngine.IsActive);
            }
        }
    }

    private async Task EnsureSessionAsync(
        RawInputDeviceDescriptor descriptor,
        int dpi,
        int pollingHz,
        double displayScale)
    {
        var signature = string.Create(
            CultureInfo.InvariantCulture,
            $"{descriptor.Id}|{dpi}|{pollingHz}|{displayScale:R}");
        if (_session is not null && string.Equals(signature, _profileSignature, StringComparison.Ordinal))
        {
            return;
        }

        _profile = new CaptureProfile(
            Guid.NewGuid(),
            descriptor.Id,
            descriptor.DisplayName,
            dpi,
            pollingHz,
            displayScale,
            DateTimeOffset.UtcNow);
        _profile.Validate();
        await _repository.UpsertProfileAsync(_profile);

        _session = new CaptureSession(
            Guid.NewGuid(),
            _profile.Id,
            DateTimeOffset.UtcNow,
            Assembly.GetExecutingAssembly().GetName().Version?.ToString() ?? "0.0.0",
            Environment.OSVersion.VersionString,
            _rawInput.QpcFrequency);
        await _repository.CreateSessionAsync(_session);
        _profileSignature = signature;
        Interlocked.Exchange(ref _trialOrdinal, 0);
        Volatile.Write(ref _cachedDpi, dpi);
        Volatile.Write(
            ref _cachedDegreesPerCount,
            MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(displayScale, dpi));
    }

    private async Task RawInput_PacketReceivedAsync(RawMouseEvent mouseEvent, ModifierKeys modifiers)
    {
        if (_closing)
        {
            return;
        }

        var cancellationToken = _windowLifetime.Token;
        var degreesPerCount = Volatile.Read(ref _cachedDegreesPerCount);
        var (yawBeforeEvent, pitchBeforeEvent) = _lookController.GetOrientation();
        if (IsMouseLookActive && mouseEvent.HasMovement)
        {
            Volatile.Write(ref _lastSelectedMovementQpc, mouseEvent.QpcTicks);
            _lookController.ApplyRawDelta(mouseEvent.Dx, mouseEvent.Dy, degreesPerCount);
            _velocityTracker.Record(mouseEvent.QpcTicks, mouseEvent.Dx, mouseEvent.Dy);
        }

        var shortcut = Volatile.Read(ref _armingShortcut);
        if (IsMouseLookActive &&
            !_exerciseEngine.IsActive &&
            _captureState.Lifecycle == CaptureLifecycle.Idle &&
            shortcut.MatchesMouseDown(mouseEvent.ButtonFlags, modifiers))
        {
            await Dispatcher.InvokeAsync(
                    () => ArmOrStartExerciseAsync(mouseEvent.QpcTicks), DispatcherPriority.Send, cancellationToken)
                .Task.Unwrap().WaitAsync(cancellationToken).ConfigureAwait(false);
            return;
        }

        if (_captureState.Lifecycle != CaptureLifecycle.Idle &&
            mouseEvent.QpcTicks < Volatile.Read(ref _captureArmedQpc))
        {
            return;
        }

        if (_captureState.Lifecycle == CaptureLifecycle.Armed && mouseEvent.HasMovement)
        {
            SetActiveTrialStartOrientation(yawBeforeEvent, pitchBeforeEvent);
        }

        var trial = _captureState.Handle(mouseEvent);
        if (trial is null)
        {
            return;
        }

        var (trialStartYaw, trialStartPitch) = GetActiveTrialStartOrientation();
        var (clickYaw, clickPitch) = _lookController.GetOrientation();
        var pending = Volatile.Read(ref _pendingContext);
        var reactionMs = Math.Max(
            0d,
            (trial.FirstMotionQpc - trial.ArmedQpc) * 1_000d / _rawInput.QpcFrequency);
        var flickDurationMs = trial.Metrics.DurationMicroseconds / 1_000d;

        ShotEvaluation? evaluation = null;
        if (_exerciseEngine.IsActive &&
            (trial.Status == TrialStatus.Accepted ||
             (trial.Status == TrialStatus.Invalid && trial.RejectionReason == "no_movement")))
        {
            evaluation = _exerciseEngine.EvaluateClick(
                pending.StartYawDeg,
                pending.StartPitchDeg,
                clickYaw,
                clickPitch,
                degreesPerCount,
                flickDurationMs,
                reactionMs);

            Volatile.Write(ref _hitPulseWasHit, evaluation.IsHit ? 1 : 0);
            Volatile.Write(ref _hitPulseStartTimestamp, Stopwatch.GetTimestamp());

            var enrichedContext = new TrialTaskContext(
                TaskType: pending.TaskType,
                ExerciseRunId: pending.ExerciseRunId,
                ChainIndex: pending.ChainIndex,
                TargetHit: evaluation.IsHit,
                TargetRadiusDeg: evaluation.TargetRadiusDeg,
                TargetDistanceWorld: evaluation.TargetDistanceWorld,
                TargetAngularErrorDeg: evaluation.AngularErrorDeg,
                TargetIdealDxCounts: evaluation.IdealDxCounts,
                TargetIdealDyCounts: evaluation.IdealDyCounts,
                TargetVelocityXDegPerSec: evaluation.TargetVelocityXDegPerSec,
                TargetVelocityYDegPerSec: evaluation.TargetVelocityYDegPerSec,
                InitialVelocityXMmPerSec: pending.InitialVelXMmPerSec,
                InitialVelocityYMmPerSec: pending.InitialVelYMmPerSec,
                StartYawDeg: pending.StartYawDeg,
                StartPitchDeg: pending.StartPitchDeg,
                ReactionTimeMs: reactionMs);
            trial = trial with { TaskContext = enrichedContext };

            if (!evaluation.RunCompleted && _exerciseEngine.IsActive && IsMouseLookActive && _session is not null)
            {
                var (nextVx, nextVy) = _velocityTracker.EstimateMillimetersPerSecond(
                    mouseEvent.QpcTicks,
                    Volatile.Read(ref _cachedDpi));
                Volatile.Write(
                    ref _pendingContext,
                    new PendingTrialContext(
                        pending.TaskType,
                        pending.ExerciseRunId,
                        pending.ChainIndex + 1,
                        clickYaw,
                        clickPitch,
                        nextVx,
                        nextVy));
                SetActiveTrialStartOrientation(clickYaw, clickPitch);
                Volatile.Write(ref _captureArmedQpc, mouseEvent.QpcTicks);
                _captureState.Arm(_session.Id, Interlocked.Increment(ref _trialOrdinal), mouseEvent.QpcTicks);
            }
        }
        else
        {
            trial = trial with
            {
                TaskContext = new TrialTaskContext(
                    TaskType: pending.TaskType,
                    ExerciseRunId: pending.ExerciseRunId,
                    ChainIndex: pending.ChainIndex,
                    InitialVelocityXMmPerSec: pending.InitialVelXMmPerSec,
                    InitialVelocityYMmPerSec: pending.InitialVelYMmPerSec,
                    StartYawDeg: pending.StartYawDeg,
                    StartPitchDeg: pending.StartPitchDeg,
                    ReactionTimeMs: reactionMs)
            };
        }

        if (!IsMouseLookActive)
        {
            _rawInput.SetCaptureGate(false, null);
        }

        var completedTrial = trial;
        var completedEval = evaluation;
        var completedOrigin = (trialStartYaw, trialStartPitch, degreesPerCount);
        _ = Dispatcher.BeginInvoke(async () => await CompleteTrialAsync(completedTrial, completedEval, completedOrigin));
    }

    private void RawInput_PacketDropped(object? sender, EventArgs e)
    {
        InvalidateCapture("raw_input_queue_overflow");
        _ = Dispatcher.BeginInvoke(ReleaseMouseLook);
    }

    private async Task CompleteTrialAsync(
        TrialCapture trial,
        ShotEvaluation? evaluation = null,
        (double StartYawDeg, double StartPitchDeg, double DegreesPerCount)? trajectoryOrigin = null)
    {
        var stillRunningExercise = _exerciseEngine.IsActive;
        SetCaptureControlsEnabled(!stillRunningExercise && _captureState.Lifecycle == CaptureLifecycle.Idle);
        _lastTrialId = trial.Id;

        if (_writeQueue is null || !_writeQueue.TryEnqueue(trial))
        {
            var invalidTrial = trial with
            {
                Status = TrialStatus.Invalid,
                RejectionReason = "dataset_write_queue_overflow"
            };
            await _repository.SaveTrialAsync(invalidTrial);
            trial = invalidTrial;
        }

        var countsForTraining = trial.Status == TrialStatus.Accepted &&
            trial.EffectiveTaskContext.TargetHit != false;
        if (countsForTraining)
        {
            _coverageEndpoints.Add((trial.Id, trial.Metrics.TargetDx, trial.Metrics.TargetDy));
            _exerciseEngine.RecordCoverageEndpoint(
                trial.Metrics.TargetDx,
                trial.Metrics.TargetDy,
                Volatile.Read(ref _cachedDegreesPerCount));
            if (!stillRunningExercise)
            {
                DrawCoverage();
            }
        }

        if (!stillRunningExercise)
        {
            var (startYaw, startPitch, dpc) = trajectoryOrigin ?? ResolveFallbackTrajectoryOrigin(trial);
            var directions = OpenGlTrainingSceneRenderer.BuildTrajectoryDirections(
                startYaw,
                startPitch,
                trial.Events.Select(item => (item.Dx, item.Dy)),
                dpc);
            SetDisplayTrajectory(directions);
        }

        UpdateTrialStats(trial);
        if (_speedCurvesWindow is not null)
        {
            _ = _speedCurvesWindow.RefreshAsync();
        }

        if (!stillRunningExercise)
        {
            _ = RefreshDatasetSummaryAsync();
        }

        if (evaluation?.RunCompleted == true)
        {
            DrawCoverage();
            _ = RefreshDatasetSummaryAsync();
            ShowRunSummary();
            CaptureStateText.Text = $"Série terminée — {_armingShortcut.DisplayName} pour relancer";
            SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
            FooterStatusText.Text = "Série d’exercice terminée et enregistrée dans le dataset.";
            SetCaptureControlsEnabled(true);
            return;
        }

        if (stillRunningExercise)
        {
            var definition = _exerciseEngine.CurrentDefinition;
            CaptureStateText.Text = $"{definition.DisplayName} — enchaînement actif";
            SetStateIndicator(RecordingStateBrush);
            FooterStatusText.Text =
                $"Essai #{trial.Ordinal} · {(evaluation?.IsHit == true ? "HIT" : "MISS")} · {trial.Metrics.EventCount} paquets · Échap pour arrêter.";
        }
        else
        {
            CaptureStateText.Text = trial.Status == TrialStatus.Accepted
                ? $"Essai enregistré — {_armingShortcut.DisplayName} pour recommencer"
                : $"Essai {trial.Status.ToString().ToLowerInvariant()} — {trial.RejectionReason}";
            SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
            FooterStatusText.Text =
                $"Essai #{trial.Ordinal} · {trial.Metrics.EventCount} paquets Raw Input · caméra toujours capturée.";
        }
    }

    private void StopExerciseOrCancelCapture(string reason)
    {
        var wasExercise = _exerciseEngine.IsActive;
        if (wasExercise)
        {
            _exerciseEngine.StopRun();
            ExerciseHudPanel.Visibility = Visibility.Collapsed;
            DrawCoverage();
            _ = RefreshDatasetSummaryAsync();
        }

        SummaryMetricsBadge.Visibility = Visibility.Collapsed;

        if (_captureState.Lifecycle == CaptureLifecycle.Idle)
        {
            SetCaptureControlsEnabled(true);
            SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
            if (wasExercise)
            {
                CaptureStateText.Text = $"Exercice arrêté — {_armingShortcut.DisplayName} pour relancer";
                FooterStatusText.Text = "Exercice arrêté. Tous les essais précédents sont conservés.";
            }

            return;
        }

        if (!IsMouseLookActive)
        {
            _rawInput.SetCaptureGate(false, null);
        }

        var trial = _captureState.Cancel(_rawInput.TimestampNow(), reason);
        if (trial is not null)
        {
            CompleteTrialOnUiThread(trial);
            return;
        }

        SetCaptureControlsEnabled(true);
        SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
        CaptureStateText.Text = wasExercise
            ? $"Exercice arrêté — {_armingShortcut.DisplayName} pour relancer"
            : $"Capture annulée — {_armingShortcut.DisplayName} pour armer";
        FooterStatusText.Text = wasExercise
            ? "Exercice arrêté proprement."
            : "Capture annulée avant le premier mouvement.";
    }

    private void InvalidateCapture(string reason)
    {
        _exerciseEngine.StopRun();
        _rawInput.SetCaptureGate(false, null);
        var trial = _captureState.Invalidate(_rawInput.TimestampNow(), reason);
        if (trial is not null)
        {
            CompleteTrialOnUiThread(trial);
        }
    }

    private void CompleteTrialOnUiThread(TrialCapture trial)
    {
        var (startYaw, startPitch) = GetActiveTrialStartOrientation();
        var origin = (startYaw, startPitch, Volatile.Read(ref _cachedDegreesPerCount));
        if (Dispatcher.CheckAccess())
        {
            _ = CompleteTrialAsync(trial, trajectoryOrigin: origin);
            return;
        }

        _ = Dispatcher.BeginInvoke(async () => await CompleteTrialAsync(trial, trajectoryOrigin: origin));
    }

    private async Task ExcludeLastAsync()
    {
        if (_lastTrialId is not { } trialId)
        {
            FooterStatusText.Text = "Aucun essai à exclure.";
            return;
        }

        if (_writeQueue is null)
        {
            await _repository.SetTrialStatusAsync(trialId, TrialStatus.Excluded, "excluded_by_user");
        }
        else if (!_writeQueue.TryExclude(trialId))
        {
            await _writeQueue.EnqueueExcludeAsync(trialId);
        }

        _coverageEndpoints.RemoveAll(item => item.Id == trialId);
        DrawCoverage();
        TrialStatusText.Text = "Exclu";
        TrialStatusText.Foreground = ArmedStateBrush;
        FooterStatusText.Text = "Le dernier essai est conservé en base mais exclu de l’entraînement.";
        _lastTrialId = null;
        if (_speedCurvesWindow is not null)
        {
            _ = _speedCurvesWindow.RefreshAsync();
        }

        _ = RefreshDatasetSummaryAsync();
    }

    private async Task RefreshDatasetSummaryAsync()
    {
        try
        {
            var summary = await _repository.GetDatasetTaskSummaryAsync();
            DatasetCountBadgeText.Text = $"{summary.TotalAccepted:N0} essais";

            var breakdown = summary.AcceptedByTask
                .OrderByDescending(pair => pair.Value)
                .Take(4)
                .Select(pair => $"{TrainingTaskTypes.DisplayName(pair.Key)} : {pair.Value}")
                .ToArray();
            var hitTotal = summary.HitTrials + summary.MissedTrials;
            var hitRate = hitTotal > 0
                ? $"Précision cibles : {summary.HitTrials * 100d / hitTotal:F1}% ({summary.HitTrials:N0}/{hitTotal:N0})"
                : "Aucune cible évaluée pour le moment";
            var detail = breakdown.Length > 0 ? $"\n{string.Join(" · ", breakdown)}" : string.Empty;
            DatasetSummaryText.Text = $"{hitRate}{detail}";
        }
        catch
        {
            // Keep existing display if a transient read occurs during shutdown.
        }
    }

    private async Task GenerateAndReplayAsync(bool spawnPreviewTarget)
    {
        if (_exerciseEngine.IsActive || _captureState.Lifecycle != CaptureLifecycle.Idle)
        {
            StopExerciseOrCancelCapture("generation_started");
        }

        StopReplay();
        GenerateButton.IsEnabled = false;
        GenerateOnTargetButton.IsEnabled = false;
        try
        {
            var dx = ParseInteger(GenerateDxTextBox.Text, "dx", int.MinValue, int.MaxValue);
            var dy = ParseInteger(GenerateDyTextBox.Text, "dy", int.MinValue, int.MaxValue);
            var dpi = ParseInteger(DpiTextBox.Text, "DPI", 100, 100_000);
            var outputHz = ParseComboInteger(PollingComboBox, "polling rate", 125, 8_000);
            var cmPer360 = ParseDouble(
                CmPer360TextBox.Text,
                "sensibilité souris (cm/360°)",
                MouseSensitivity.MinCmPer360,
                MouseSensitivity.MaxCmPer360);
            var horizontalFov = ParseDouble(
                FovTextBox.Text,
                "FOV 16:9 (°)",
                CameraFov.MinHorizontalFovDegrees,
                CameraFov.MaxHorizontalFovDegrees);
            Volatile.Write(
                ref _cachedVerticalFovDegrees,
                CameraFov.Horizontal16By9ToVerticalDegrees(horizontalFov));
            var degreesPerMillimeter = MouseSensitivity.CmPer360ToDegreesPerMillimeter(cmPer360);
            var seed = long.TryParse(GenerateSeedTextBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedSeed)
                ? parsedSeed
                : throw new FormatException("Seed invalide.");
            var mode = SelectedGenerationMode();
            var taskType = (GenerateTaskComboBox.SelectedItem as ComboBoxItem)?.Tag?.ToString();
            if (string.IsNullOrWhiteSpace(taskType))
            {
                taskType = null;
            }

            double? targetRadiusDeg = ParseOptionalDouble(GenerateTargetRadiusTextBox.Text, 0.25d, 15d);
            double? targetRadiusMm = targetRadiusDeg.HasValue ? targetRadiusDeg.Value / degreesPerMillimeter : null;
            double? guidanceScale = ParseOptionalDouble(GenerateGuidanceTextBox.Text, 0d, 10d);

            var artifact = ArtifactPathTextBox.Text.Trim();
            var absoluteArtifact = ResolveArtifactDirectory(artifact);
            if (mode == "diffusion" && !IsModelArtifactAvailable(absoluteArtifact))
            {
                throw new InvalidOperationException(
                    "Aucun modèle diffusion entraîné n’est disponible. Exécute scripts\\train-example.ps1.");
            }

            if (mode == "baseline" && !Directory.Exists(Path.Combine(_repositoryRoot, artifact)))
            {
                artifact = string.Empty;
            }

            var (currentYaw, currentPitch) = _lookController.GetOrientation();
            var degreesPerCount = MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(degreesPerMillimeter, dpi);
            if (spawnPreviewTarget)
            {
                _exerciseEngine.SpawnSandboxPreviewTarget(
                    currentYaw,
                    currentPitch,
                    dx,
                    dy,
                    degreesPerCount,
                    angularRadiusDeg: targetRadiusDeg ?? 1.5d);
            }
            else
            {
                _exerciseEngine.ClearSandboxPreviewTarget();
            }

            var request = new TrajectoryRequest(
                DxCounts: dx,
                DyCounts: dy,
                Dpi: dpi,
                OutputHz: outputHz,
                Seed: seed,
                Mode: mode,
                TaskType: taskType,
                TargetRadiusMm: targetRadiusMm,
                StartPitchDeg: currentPitch,
                GuidanceScale: guidanceScale);

            GenerationStatusText.Foreground = SecondaryTextSolidBrush;
            GenerationStatusText.Text = "Génération en cours…";
            var result = await _generator.GenerateAsync(request, artifact);
            StartReplay(result, dpi, degreesPerMillimeter);
            var warningText = result.Warnings.Count == 0 ? "aucun avertissement" : string.Join(" · ", result.Warnings);
            GenerationStatusText.Foreground = result.Warnings.Count == 0 ? HitFeedbackBrush : ArmedStateBrush;
            GenerationStatusText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"{result.ModelVersion} · {result.ClickAtUs / 1_000d:F0} ms · " +
                $"couverture {result.CoverageScore:F3} · {warningText}");
        }
        catch (Exception exception)
        {
            GenerationStatusText.Foreground = MissFeedbackBrush;
            GenerationStatusText.Text = exception.Message;
            ShowError("Génération impossible", exception);
        }
        finally
        {
            GenerateButton.IsEnabled = true;
            GenerateOnTargetButton.IsEnabled = true;
        }
    }

    private void StartReplay(TrajectoryResult result, int dpi, double degreesPerMillimeter)
    {
        var (startYaw, startPitch) = _lookController.GetOrientation();
        var startDirection = OpenGlTrainingSceneRenderer.CreateCameraDirection(startYaw, startPitch);
        lock (_replayGate)
        {
            _sharedTrajectoryDirections.Clear();
            _sharedTrajectoryDirections.Add(startDirection);
            Interlocked.Increment(ref _trajectoryVersion);
            _activeReplay = result;
            _replayStopwatch = Stopwatch.StartNew();
            _replayScheduledMicroseconds = 0;
            _replayIndex = 0;
            _replayDegreesPerCount = MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(degreesPerMillimeter, dpi);
        }

        CaptureStateText.Text = "Replay sandbox dans la caméra 3D";
        SetStateIndicator(LockedStateBrush);
    }

    private void StopReplay()
    {
        lock (_replayGate)
        {
            _activeReplay = null;
            _replayStopwatch = null;
            _replayScheduledMicroseconds = 0;
            _replayIndex = 0;
        }
    }

    private void InitializeGenerationMode()
    {
        var artifact = ResolveArtifactDirectory(ArtifactPathTextBox.Text.Trim());
        GenerationModeComboBox.SelectedIndex = IsModelArtifactAvailable(artifact) ? 0 : 1;
        UpdateGenerationModeHint();
    }

    private void GenerationModeComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e) =>
        UpdateGenerationModeHint();

    private void UpdateGenerationModeHint()
    {
        if (GenerationStatusText is null || ArtifactPathTextBox is null)
        {
            return;
        }

        if (SelectedGenerationMode() == "baseline")
        {
            GenerationStatusText.Foreground = SecondaryTextSolidBrush;
            GenerationStatusText.Text =
                "Baseline mathématique : ligne minimum-jerk, sans trajectoires apprises.";
            return;
        }

        var artifact = ResolveArtifactDirectory(ArtifactPathTextBox.Text.Trim());
        if (IsModelArtifactAvailable(artifact))
        {
            GenerationStatusText.Foreground = HitFeedbackBrush;
            GenerationStatusText.Text = "Modèle diffusion entraîné détecté — les trajectoires du dataset seront utilisées.";
        }
        else
        {
            GenerationStatusText.Foreground = ArmedStateBrush;
            GenerationStatusText.Text = "Aucun modèle entraîné détecté à ce chemin. Lance scripts\\train-example.ps1 ou choisis un dossier d’artefact.";
        }
    }

    private string SelectedGenerationMode() =>
        (GenerationModeComboBox.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "baseline";

    private string ResolveArtifactDirectory(string artifactPath)
    {
        if (string.IsNullOrWhiteSpace(artifactPath))
        {
            return _repositoryRoot;
        }

        try
        {
            return Path.GetFullPath(
                Path.IsPathRooted(artifactPath)
                    ? artifactPath
                    : Path.Combine(_repositoryRoot, artifactPath));
        }
        catch (Exception)
        {
            return _repositoryRoot;
        }
    }

    private static bool IsModelArtifactAvailable(string artifactDirectory) =>
        File.Exists(Path.Combine(artifactDirectory, "metadata.json")) &&
        File.Exists(Path.Combine(artifactDirectory, "diffusion.safetensors")) &&
        File.Exists(Path.Combine(artifactDirectory, "duration.safetensors")) &&
        File.Exists(Path.Combine(artifactDirectory, "coverage.npz")) &&
        File.Exists(Path.Combine(artifactDirectory, "normalization.npz"));

    private void ToggleFullScreen()
    {
        if (_captureState.Lifecycle != CaptureLifecycle.Idle || _exerciseEngine.IsActive)
        {
            CaptureStateText.Text = "Arrête l’exercice ou l’essai avant de changer l’affichage";
            return;
        }

        StopReplay();
        if (_isFullScreen)
        {
            ExitFullScreen();
        }
        else
        {
            EnterFullScreen();
        }
    }

    private void EnterFullScreen()
    {
        _windowStateBeforeFullScreen = WindowState;
        _windowStyleBeforeFullScreen = WindowStyle;
        _resizeModeBeforeFullScreen = ResizeMode;
        _topmostBeforeFullScreen = Topmost;

        _isFullScreen = true;
        WindowState = WindowState.Normal;
        WindowStyle = WindowStyle.None;
        ResizeMode = ResizeMode.NoResize;
        Topmost = true;
        if (WindowChrome.GetWindowChrome(this) is { } chrome)
        {
            chrome.CaptionHeight = 0;
            chrome.ResizeBorderThickness = new Thickness(0);
        }

        DwmWindowHelper.ApplyDarkFrame(this, roundedCorners: false);
        OuterChromeContainer.Margin = new Thickness(0);
        TitleBarPanel.Visibility = Visibility.Collapsed;
        SidebarPanel.Visibility = Visibility.Collapsed;
        FooterPanel.Visibility = Visibility.Collapsed;
        RootLayout.Margin = new Thickness(0);
        CaptureColumn.Width = new GridLength(1, GridUnitType.Star);
        SidebarColumn.Width = new GridLength(0);
        CapturePanel.Margin = new Thickness(0);
        CapturePanel.CornerRadius = new CornerRadius(0);
        CapturePanel.BorderThickness = new Thickness(0);
        FullScreenButtonText.Text = "Quitter";
        FullScreenIconPath.Data = (Geometry)FindResource("IconExitFullscreen");
        WindowState = WindowState.Maximized;
        RefreshSceneAfterLayout();
    }

    private void ExitFullScreen()
    {
        _isFullScreen = false;
        WindowState = WindowState.Normal;
        Topmost = _topmostBeforeFullScreen;
        WindowStyle = _windowStyleBeforeFullScreen;
        ResizeMode = _resizeModeBeforeFullScreen;
        if (WindowChrome.GetWindowChrome(this) is { } chrome)
        {
            chrome.CaptionHeight = 42;
            chrome.ResizeBorderThickness = new Thickness(6);
        }

        DwmWindowHelper.ApplyDarkFrame(this, roundedCorners: true);
        TitleBarPanel.Visibility = Visibility.Visible;
        SidebarPanel.Visibility = Visibility.Visible;
        FooterPanel.Visibility = Visibility.Visible;
        RootLayout.Margin = new Thickness(14, 12, 14, 10);
        CaptureColumn.Width = new GridLength(1, GridUnitType.Star);
        SidebarColumn.Width = new GridLength(408);
        CapturePanel.Margin = new Thickness(0, 0, 14, 0);
        CapturePanel.CornerRadius = new CornerRadius(12);
        CapturePanel.BorderThickness = new Thickness(1);
        FullScreenButtonText.Text = "Plein écran";
        FullScreenIconPath.Data = (Geometry)FindResource("IconFullscreen");
        WindowState = _windowStateBeforeFullScreen;
        UpdateMaximizedChromePadding();
        RefreshSceneAfterLayout();
    }

    private void RefreshSceneAfterLayout() =>
        _ = Dispatcher.BeginInvoke(
            () =>
            {
                if (IsMouseLookActive)
                {
                    RefreshMouseLookBounds();
                }
            },
            DispatcherPriority.Loaded);

    /// <summary>
    /// Runs on the dedicated OpenGL 4.1 render thread at uncapped native FPS (400-2000+ FPS).
    /// Performs zero WPF UI calls and zero per-frame managed heap allocations.
    /// </summary>
    private void RenderThread_OnFrame(int pixelWidth, int pixelHeight, double deltaSeconds)
    {
        if (AdvanceReplayOnRenderThread())
        {
            _ = Dispatcher.BeginInvoke(() =>
            {
                CaptureStateText.Text = "Replay 3D terminé — orientation conservée";
                SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
            });
        }

        var (yaw, pitch) = _lookController.GetOrientation();
        var wasActive = _exerciseEngine.IsActive;
        _exerciseEngine.Update(deltaSeconds, yaw, pitch);
        var aspect = pixelHeight > 0 ? (double)pixelWidth / pixelHeight : 16d / 9d;
        var verticalFovDegrees = Volatile.Read(ref _cachedVerticalFovDegrees);

        _exerciseEngine.CopyRenderState(
            yaw,
            pitch,
            aspect,
            _renderTargetsBuffer,
            _renderBurstsBuffer,
            out var offscreenIndicator,
            out var isActive,
            out var isCompleted,
            out var hoveringTarget,
            verticalFovDegrees);

        if (wasActive && isCompleted)
        {
            _ = Dispatcher.BeginInvoke(OnExerciseTimerCompletedOnUiThread);
        }

        var version = Volatile.Read(ref _trajectoryVersion);
        if (version != _renderTrajectoryVersion)
        {
            lock (_replayGate)
            {
                _renderTrajectoryCache.Clear();
                _renderTrajectoryCache.AddRange(_sharedTrajectoryDirections);
                _renderTrajectoryVersion = Volatile.Read(ref _trajectoryVersion);
            }
        }

        var ringColor = hoveringTarget
            ? GlCrosshairHoverColor
            : _captureState.Lifecycle switch
            {
                CaptureLifecycle.Armed => GlCrosshairArmedColor,
                CaptureLifecycle.Recording => GlCrosshairRecordingColor,
                _ => GlCrosshairIdleColor
            };

        var pulseStart = Volatile.Read(ref _hitPulseStartTimestamp);
        var hasPulse = false;
        var pulseProgress = 0f;
        var pulseWasHit = false;
        if (pulseStart != 0)
        {
            var elapsedMs = (Stopwatch.GetTimestamp() - pulseStart) * 1_000d / Stopwatch.Frequency;
            const double pulseDurationMs = 190d;
            if (elapsedMs >= 0d && elapsedMs < pulseDurationMs)
            {
                hasPulse = true;
                pulseProgress = (float)(elapsedMs / pulseDurationMs);
                pulseWasHit = Volatile.Read(ref _hitPulseWasHit) != 0;
            }
            else if (elapsedMs >= pulseDurationMs)
            {
                Volatile.Write(ref _hitPulseStartTimestamp, 0);
            }
        }

        var showSkyTargets = _exerciseEngine.IsFreeFlickMode && _renderTargetsBuffer.Count == 0;
        var hud = new HudOverlayState(
            ringColor,
            hasPulse,
            pulseProgress,
            pulseWasHit,
            offscreenIndicator,
            isActive || _renderTrajectoryCache.Count < 2 ? null : _renderTrajectoryCache,
            _renderTrajectoryVersion);

        _sceneRenderer.Render(
            pixelWidth,
            pixelHeight,
            yaw,
            pitch,
            _renderTargetsBuffer,
            _renderBurstsBuffer,
            showSkyTargets,
            hud,
            verticalFovDegrees);
    }

    private bool AdvanceReplayOnRenderThread()
    {
        if (Volatile.Read(ref _activeReplay) is null)
        {
            return false;
        }

        lock (_replayGate)
        {
            if (_activeReplay is null || _replayStopwatch is null)
            {
                return false;
            }

            var changed = false;
            var elapsedMicroseconds = _replayStopwatch.Elapsed.TotalMicroseconds;
            while (_replayIndex < _activeReplay.Samples.Count)
            {
                var sample = _activeReplay.Samples[_replayIndex];
                if (_replayScheduledMicroseconds + sample.DtUs > elapsedMicroseconds)
                {
                    break;
                }

                _replayScheduledMicroseconds += sample.DtUs;
                var (stepYaw, stepPitch) = _lookController.ApplyRawDeltaAndGetOrientation(
                    sample.Dx,
                    sample.Dy,
                    _replayDegreesPerCount);
                if (sample.Dx != 0 || sample.Dy != 0)
                {
                    var nextDirection = OpenGlTrainingSceneRenderer.CreateCameraDirection(stepYaw, stepPitch);
                    if (_sharedTrajectoryDirections.Count == 0 ||
                        (nextDirection - _sharedTrajectoryDirections[^1]).LengthSquared > 1e-12f)
                    {
                        _sharedTrajectoryDirections.Add(nextDirection);
                        changed = true;
                    }
                }

                _replayIndex++;
            }

            if (changed)
            {
                Interlocked.Increment(ref _trajectoryVersion);
            }

            if (_replayIndex >= _activeReplay.Samples.Count)
            {
                _activeReplay = null;
                _replayStopwatch = null;
                _replayScheduledMicroseconds = 0;
                _replayIndex = 0;
                return true;
            }

            return false;
        }
    }

    private void OnExerciseTimerCompletedOnUiThread()
    {
        if (_captureState.Lifecycle != CaptureLifecycle.Idle)
        {
            _ = _captureState.Cancel(_rawInput.TimestampNow(), "exercise_timer_elapsed");
        }

        DrawCoverage();
        _ = RefreshDatasetSummaryAsync();
        ShowRunSummary();
        CaptureStateText.Text = $"Série terminée — {_armingShortcut.DisplayName} pour relancer";
        SetStateIndicator(IsMouseLookActive ? LockedStateBrush : IdleStateBrush);
        SetCaptureControlsEnabled(true);
    }

    private void ShowRunSummary()
    {
        var (yaw, pitch) = _lookController.GetOrientation();
        var status = _exerciseEngine.GetRenderSnapshot(yaw, pitch, 16d / 9d).Status;
        SummaryMetricsText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"Série terminée ({status.DisplayName}) · {status.Hits} hits / {status.Misses} miss · " +
            $"{status.AccuracyPercent:F1}% · {status.HitsPerMinute:F0}/min · " +
            $"flick {status.MeanFlickMs:F0} ms · RT {status.MeanReactionMs:F0} ms · err {status.MeanAngularErrorDeg:F2}°");
        SummaryMetricsBadge.Visibility = Visibility.Visible;
        ExerciseHudPanel.Visibility = Visibility.Collapsed;
    }

    private void VisualTimer_Tick(object? sender, EventArgs e)
    {
        var fps = GameViewport.CurrentFps;
        var dropped = _rawInput.DroppedPackets;
        DroppedPacketText.Text =
            $"File Raw Input : {_rawInput.PendingPackets} en attente · {dropped} perte(s)";
        QueueHealthDot.Fill = dropped == 0 ? HitFeedbackBrush : MissFeedbackBrush;

        var (yaw, pitch) = _lookController.GetOrientation();
        SceneOrientationText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"yaw {yaw:F1}° · pitch {pitch:F1}° · {fps:F0} FPS");

        if (_exerciseEngine.IsActive)
        {
            var status = _exerciseEngine.GetRenderSnapshot(yaw, pitch, 16d / 9d).Status;
            ExerciseHudPanel.Visibility = Visibility.Visible;
            HudModeText.Text = status.DisplayName;
            if (status.TimeRemainingSeconds is { } remaining)
            {
                var ts = TimeSpan.FromSeconds(Math.Ceiling(remaining));
                HudTimerText.Text = $"{ts.Minutes:D2}:{ts.Seconds:D2}";
            }
            else if (status.TargetQuota is { } quota)
            {
                HudTimerText.Text = $"{status.Hits} / {quota}";
            }
            else
            {
                var ts = TimeSpan.FromSeconds(status.ElapsedSeconds);
                HudTimerText.Text = $"{ts.Minutes:D2}:{ts.Seconds:D2}";
            }

            HudScoreText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"{status.Hits} hits · {status.AccuracyPercent:F0}%");
            HudPaceText.Text = status.TaskType == TrainingTaskTypes.CoverageDrill
                ? string.Create(CultureInfo.InvariantCulture, $"couv. {status.CoverageFillPercent:F0}% · série {status.CurrentStreak}")
                : string.Create(CultureInfo.InvariantCulture, $"{status.HitsPerMinute:F0}/min · série {status.CurrentStreak}");
            if (!string.IsNullOrWhiteSpace(status.LastFeedback))
            {
                HudFeedbackText.Text = status.LastFeedback;
                HudFeedbackText.Foreground = status.LastShotWasHit == true ? HitFeedbackBrush : MissFeedbackBrush;
            }

            return;
        }

        if (_captureState.Lifecycle == CaptureLifecycle.Idle)
        {
            return;
        }

        var snapshot = _captureState.GetSnapshot();
        if (snapshot.Lifecycle == CaptureLifecycle.Armed)
        {
            CaptureStateText.Text = "Armé — commence le flick";
            SetStateIndicator(ArmedStateBrush);
        }
        else if (snapshot.Lifecycle == CaptureLifecycle.Recording)
        {
            CaptureStateText.Text = $"Enregistrement — {snapshot.Events.Count} paquets";
            SetStateIndicator(RecordingStateBrush);
        }
    }

    private void RefreshCachedSensitivity()
    {
        var parsedDpi = ParseIntegerOrDefault(DpiTextBox.Text, -1);
        var dpi = parsedDpi is >= 100 and <= 100_000
            ? parsedDpi
            : (_profile?.Dpi ?? 800);

        var parsedCmPer360 = ParseDoubleOrDefault(CmPer360TextBox.Text, double.NaN);
        var degreesPerMillimeter = double.IsFinite(parsedCmPer360) &&
            parsedCmPer360 >= MouseSensitivity.MinCmPer360 &&
            parsedCmPer360 <= MouseSensitivity.MaxCmPer360
            ? MouseSensitivity.CmPer360ToDegreesPerMillimeter(parsedCmPer360)
            : (_profile?.DisplayPixelsPerMillimeter ??
               MouseSensitivity.CmPer360ToDegreesPerMillimeter(MouseSensitivity.DefaultCmPer360));

        Volatile.Write(ref _cachedDpi, dpi);
        Volatile.Write(
            ref _cachedDegreesPerCount,
            MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(degreesPerMillimeter, dpi));

        var parsedFov = ParseDoubleOrDefault(FovTextBox.Text, double.NaN);
        if (double.IsFinite(parsedFov) &&
            parsedFov >= CameraFov.MinHorizontalFovDegrees &&
            parsedFov <= CameraFov.MaxHorizontalFovDegrees)
        {
            Volatile.Write(
                ref _cachedVerticalFovDegrees,
                CameraFov.Horizontal16By9ToVerticalDegrees(parsedFov));
        }
    }

    private void SetActiveTrialStartOrientation(double yawDegrees, double pitchDegrees)
    {
        lock (_replayGate)
        {
            _activeTrialStartYaw = yawDegrees;
            _activeTrialStartPitch = pitchDegrees;
        }
    }

    private (double YawDegrees, double PitchDegrees) GetActiveTrialStartOrientation()
    {
        lock (_replayGate)
        {
            return (_activeTrialStartYaw, _activeTrialStartPitch);
        }
    }

    private (double StartYawDeg, double StartPitchDeg, double DegreesPerCount) ResolveFallbackTrajectoryOrigin(
        TrialCapture trial)
    {
        var context = trial.EffectiveTaskContext;
        var (activeYaw, activePitch) = GetActiveTrialStartOrientation();
        return (
            context.StartYawDeg ?? activeYaw,
            context.StartPitchDeg ?? activePitch,
            Volatile.Read(ref _cachedDegreesPerCount));
    }

    private void SetDisplayTrajectory(IEnumerable<Vector3> worldDirections)
    {
        lock (_replayGate)
        {
            _sharedTrajectoryDirections.Clear();
            _sharedTrajectoryDirections.AddRange(worldDirections);
            Interlocked.Increment(ref _trajectoryVersion);
        }
    }

    private void ClearTrajectoryOverlay()
    {
        lock (_replayGate)
        {
            _sharedTrajectoryDirections.Clear();
            Interlocked.Increment(ref _trajectoryVersion);
        }
    }

    private void UpdateTrialStats(TrialCapture trial)
    {
        var degreesPerCount = Volatile.Read(ref _cachedDegreesPerCount);
        var yawDegrees = trial.Metrics.TargetDx * degreesPerCount;
        var pitchDegrees = -trial.Metrics.TargetDy * degreesPerCount;
        var context = trial.EffectiveTaskContext;
        EndpointText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"({trial.Metrics.TargetDx}, {trial.Metrics.TargetDy}) · {yawDegrees:F1}°, {pitchDegrees:F1}°");
        var reactionSuffix = context.ReactionTimeMs is { } reaction
            ? string.Create(CultureInfo.InvariantCulture, $" / RT {reaction:F0} ms")
            : string.Empty;
        DurationText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"{trial.Metrics.DurationMicroseconds / 1_000d:F1} ms{reactionSuffix}");
        PacketCountText.Text = trial.Metrics.EventCount.ToString(CultureInfo.InvariantCulture);
        PathLengthText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"{trial.Metrics.PathLengthCounts:F0} ct · {trial.Metrics.PathLengthCounts * degreesPerCount:F1}°");
        EffectiveHzText.Text = string.Create(CultureInfo.InvariantCulture, $"{trial.Metrics.EffectivePacketHz:F0} Hz");
        IntervalText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"{trial.Metrics.MedianIntervalMicroseconds / 1_000d:F2} / {trial.Metrics.MaximumIntervalMicroseconds / 1_000d:F2} ms");
        PauseCountText.Text = trial.Metrics.PauseCount.ToString(CultureInfo.InvariantCulture);

        var taskLabel = TrainingTaskTypes.DisplayName(context.TaskType);
        if (context.TargetHit is { } hit)
        {
            var errText = context.TargetAngularErrorDeg is { } err
                ? string.Create(CultureInfo.InvariantCulture, $" ({err:F2}°)")
                : string.Empty;
            TrialStatusText.Text = $"{taskLabel} · {(hit ? "HIT" : "MISS")}{errText}";
            TrialStatusText.Foreground = hit ? HitFeedbackBrush : MissFeedbackBrush;
        }
        else
        {
            TrialStatusText.Text = $"{taskLabel} · {trial.Status.ToString().ToLowerInvariant()}";
            TrialStatusText.Foreground = trial.Status == TrialStatus.Accepted ? HitFeedbackBrush : ArmedStateBrush;
        }
    }

    private void DrawCoverage()
    {
        if (CoverageCanvas.ActualWidth <= 0 || CoverageCanvas.ActualHeight <= 0)
        {
            return;
        }

        CoverageCanvas.Children.Clear();
        var width = CoverageCanvas.ActualWidth;
        var height = CoverageCanvas.ActualHeight;
        var centerX = width / 2d;
        var centerY = height / 2d;
        var radius = Math.Max(20, Math.Min(centerX, centerY) - 14);

        // Subtle radial ambient glow inside the radar disc
        var radarBackdrop = new Ellipse
        {
            Width = radius * 2,
            Height = radius * 2,
            Fill = new RadialGradientBrush(
                Color.FromArgb(24, 62, 226, 184),
                Color.FromArgb(4, 14, 24, 38))
        };
        Canvas.SetLeft(radarBackdrop, centerX - radius);
        Canvas.SetTop(radarBackdrop, centerY - radius);
        CoverageCanvas.Children.Add(radarBackdrop);

        var ringBrush = new SolidColorBrush(Color.FromRgb(29, 44, 62));
        var axisBrush = new SolidColorBrush(Color.FromArgb(140, 38, 57, 79));

        for (var ring = 1; ring <= 4; ring++)
        {
            var ringRadius = radius * ring / 4d;
            var ellipse = new Ellipse
            {
                Width = ringRadius * 2,
                Height = ringRadius * 2,
                Stroke = ring == 4 ? new SolidColorBrush(Color.FromRgb(42, 64, 88)) : ringBrush,
                StrokeThickness = 1
            };
            Canvas.SetLeft(ellipse, centerX - ringRadius);
            Canvas.SetTop(ellipse, centerY - ringRadius);
            CoverageCanvas.Children.Add(ellipse);
        }

        // Cardinal & subtle 45° diagonal radar guides
        AddCoverageLine(centerX - radius - 6, centerY, centerX + radius + 6, centerY, axisBrush);
        AddCoverageLine(centerX, centerY - radius - 6, centerX, centerY + radius + 6, axisBrush);
        var diag = radius * 0.7071d;
        var diagBrush = new SolidColorBrush(Color.FromArgb(65, 38, 57, 79));
        AddCoverageLine(centerX - diag, centerY - diag, centerX + diag, centerY + diag, diagBrush);
        AddCoverageLine(centerX - diag, centerY + diag, centerX + diag, centerY - diag, diagBrush);

        var maxDistance = Math.Max(1d, _coverageEndpoints.Count == 0
            ? 1d
            : _coverageEndpoints.Max(item => Math.Sqrt((double)item.Dx * item.Dx + (double)item.Dy * item.Dy)));

        if (CoverageScaleText is not null)
        {
            CoverageScaleText.Text = _coverageEndpoints.Count == 0
                ? "aucun essai"
                : string.Create(CultureInfo.InvariantCulture, $"rayon {maxDistance:F0} ct");
        }

        var dotBrush = new SolidColorBrush(Color.FromArgb(155, 62, 226, 184));
        dotBrush.Freeze();

        var recent = _coverageEndpoints.TakeLast(2_000).ToArray();
        for (var i = 0; i < recent.Length; i++)
        {
            var endpoint = recent[i];
            var x = centerX + endpoint.Dx / maxDistance * radius;
            var y = centerY + endpoint.Dy / maxDistance * radius;
            var isLatest = i == recent.Length - 1;
            var dot = new Ellipse
            {
                Width = isLatest ? 6 : 3.5,
                Height = isLatest ? 6 : 3.5,
                Fill = isLatest ? ArmedStateBrush : dotBrush
            };
            Canvas.SetLeft(dot, x - dot.Width / 2d);
            Canvas.SetTop(dot, y - dot.Height / 2d);
            CoverageCanvas.Children.Add(dot);
        }

        // Crisp center reticle point
        var centerPin = new Ellipse
        {
            Width = 5,
            Height = 5,
            Fill = new SolidColorBrush(Color.FromRgb(220, 236, 250))
        };
        Canvas.SetLeft(centerPin, centerX - 2.5);
        Canvas.SetTop(centerPin, centerY - 2.5);
        CoverageCanvas.Children.Add(centerPin);
    }

    private void AddCoverageLine(double x1, double y1, double x2, double y2, Brush stroke)
    {
        CoverageCanvas.Children.Add(new Line
        {
            X1 = x1,
            Y1 = y1,
            X2 = x2,
            Y2 = y2,
            Stroke = stroke,
            StrokeThickness = 1
        });
    }

    private void RefreshDeviceList()
    {
        _refreshingDevices = true;
        try
        {
            var previous = (DeviceComboBox.SelectedItem as RawInputDeviceDescriptor)?.Id
                ?? _preferredDeviceId;
            var devices = _rawInput.Devices;
            DeviceComboBox.ItemsSource = devices;
            DeviceComboBox.SelectedItem = devices.FirstOrDefault(item =>
                string.Equals(item.Id, previous, StringComparison.OrdinalIgnoreCase));
            if (DeviceComboBox.SelectedItem is null && devices.Count > 0)
            {
                DeviceComboBox.SelectedIndex = 0;
            }

            if (HeaderDeviceText is not null)
            {
                HeaderDeviceText.Text = (DeviceComboBox.SelectedItem as RawInputDeviceDescriptor)?.DisplayName
                    ?? "Aucune souris détectée";
            }

            FooterStatusText.Text = devices.Count switch
            {
                0 => "Aucune interface souris Raw Input détectée.",
                1 => "1 interface souris Raw Input détectée.",
                _ => $"{devices.Count} interfaces souris détectées — sélectionne ta souris active dans l’onglet Matériel."
            };
        }
        finally
        {
            _refreshingDevices = false;
        }
    }

    private void SetCaptureControlsEnabled(bool enabled)
    {
        DeviceComboBox.IsEnabled = enabled;
        DpiTextBox.IsEnabled = enabled;
        PollingComboBox.IsEnabled = enabled;
        CmPer360TextBox.IsEnabled = enabled;
        FovTextBox.IsEnabled = enabled;
        FovPresetsPanel.IsEnabled = enabled;
        ExerciseComboBox.IsEnabled = enabled;
        DifficultyComboBox.IsEnabled = enabled;
        GoalModeComboBox.IsEnabled = enabled;
        ArmButton.IsEnabled = enabled;
        GenerateButton.IsEnabled = enabled;
        GenerateOnTargetButton.IsEnabled = enabled;
        FullScreenButton.IsEnabled = enabled;
        TitleFullScreenButton.IsEnabled = enabled;
        SpeedCurvesButton.IsEnabled = enabled && _initialized;
        MergeDatasetsButton.IsEnabled = enabled && _initialized && !_mergingDatasets && !_exportingColab;
        ExportColabButton.IsEnabled = enabled && _initialized && !_exportingColab && !_mergingDatasets;
        ArmingShortcutButton.IsEnabled = enabled && _initialized;
        ResetArmingShortcutButton.IsEnabled = enabled && _initialized;
    }

    private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        var key = e.Key == Key.System ? e.SystemKey : e.Key;
        if (_choosingArmingShortcut)
        {
            e.Handled = true;
            if (e.IsRepeat || ArmingShortcut.IsModifierKey(key))
            {
                return;
            }

            if (key == Key.Escape)
            {
                CancelArmingShortcutSelection();
                return;
            }

            var shortcut = new ArmingShortcut(key, Keyboard.Modifiers);
            if (!shortcut.IsValid)
            {
                ArmingShortcutHintText.Text = "Cette touche est réservée. Choisis une autre touche ou Échap pour annuler.";
                return;
            }

            SaveArmingShortcut(shortcut);
            return;
        }

        var editingText = !IsMouseLookActive &&
            (Keyboard.FocusedElement is TextBox ||
             DeviceComboBox.IsKeyboardFocusWithin || PollingComboBox.IsKeyboardFocusWithin ||
             GenerationModeComboBox.IsKeyboardFocusWithin || ExerciseComboBox.IsKeyboardFocusWithin ||
             DifficultyComboBox.IsKeyboardFocusWithin || GoalModeComboBox.IsKeyboardFocusWithin ||
             GenerateTaskComboBox.IsKeyboardFocusWithin || FpsCapComboBox.IsKeyboardFocusWithin);
        if (key == Key.F11)
        {
            ToggleFullScreen();
            e.Handled = true;
        }
        else if (key == Key.Escape)
        {
            if (_exerciseEngine.IsActive || _captureState.Lifecycle != CaptureLifecycle.Idle)
            {
                StopExerciseOrCancelCapture("cancelled_by_user");
                e.Handled = true;
                return;
            }

            if (IsMouseLookActive)
            {
                ReleaseMouseLook();
                CaptureStateText.Text = "Souris libérée — clique dans la scène pour reprendre";
                SetStateIndicator(IdleStateBrush);
            }
            else if (_isFullScreen)
            {
                ExitFullScreen();
            }

            e.Handled = true;
        }
        else if (!editingText && _armingShortcut.Matches(key, Keyboard.Modifiers))
        {
            if (!e.IsRepeat)
            {
                _ = ArmOrStartExerciseAsync();
            }

            e.Handled = true;
        }
        else if (!editingText && key == Key.Back)
        {
            _ = ExcludeLastAsync();
            e.Handled = true;
        }
    }

    private void Window_PreviewMouseDown(object sender, MouseButtonEventArgs e)
    {
        if (!_choosingArmingShortcut)
        {
            return;
        }

        e.Handled = true;
        var shortcut = new ArmingShortcut(Key.None, Keyboard.Modifiers, e.ChangedButton);
        if (shortcut.IsValid)
        {
            SaveArmingShortcut(shortcut);
        }
        else
        {
            ArmingShortcutHintText.Text = "Cette combinaison est réservée. Choisis un autre raccourci ou Échap pour annuler.";
        }
    }

    private void MainWindow_Deactivated(object? sender, EventArgs e)
    {
        if (!_closing)
        {
            CancelArmingShortcutSelection();
            InvalidateCapture("focus_lost");
            ReleaseMouseLook();
        }
    }

    private void CoverageCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => DrawCoverage();

    private void RawInput_DevicesChanged(object? sender, EventArgs e) =>
        _ = Dispatcher.BeginInvoke(() =>
        {
            var activeDevice = _profile?.DeviceId;
            if ((_captureState.Lifecycle != CaptureLifecycle.Idle || _exerciseEngine.IsActive) &&
                activeDevice is not null &&
                !_rawInput.Devices.Any(item =>
                    string.Equals(item.Id, activeDevice, StringComparison.OrdinalIgnoreCase)))
            {
                InvalidateCapture("device_disconnected");
                ReleaseMouseLook();
            }
            else if (IsMouseLookActive &&
                     _mouseLookDeviceId is not null &&
                     !_rawInput.Devices.Any(item =>
                         string.Equals(item.Id, _mouseLookDeviceId, StringComparison.OrdinalIgnoreCase)))
            {
                ReleaseMouseLook();
            }

            RefreshDeviceList();
        });

    private void RawInput_IgnoredMouseMovement(object? sender, string deviceId)
    {
        if (_closing || !IsMouseLookActive)
        {
            return;
        }

        var nowQpc = _rawInput.TimestampNow();
        var lastActive = Volatile.Read(ref _lastSelectedMovementQpc);
        if (lastActive != 0 && (nowQpc - lastActive) < _rawInput.QpcFrequency / 2)
        {
            return;
        }

        _ = Dispatcher.BeginInvoke(() =>
        {
            if (_closing || !IsMouseLookActive)
            {
                return;
            }

            var other = _rawInput.Devices.FirstOrDefault(item =>
                string.Equals(item.Id, deviceId, StringComparison.OrdinalIgnoreCase));
            var otherName = other?.DisplayName ?? deviceId;
            MouseLockHintText.Text =
                $"⚠ Mouvement détecté sur une autre souris ({otherName}) — appuie sur Échap et sélectionne-la dans Matériel.";
            FooterStatusText.Text =
                $"Souris sélectionnée inactive · mouvement reçu depuis : {otherName}";
        });
    }

    private void RawInput_ServiceError(object? sender, Exception exception)
    {
        if (_closing)
        {
            return;
        }

        if (!_closing && (_captureState.Lifecycle != CaptureLifecycle.Idle || _exerciseEngine.IsActive))
        {
            InvalidateCapture("raw_input_error");
        }

        _ = Dispatcher.BeginInvoke(() =>
        {
            ReleaseMouseLook();
            FooterStatusText.Text = $"Raw Input : {exception.Message}";
        });
    }

    private void WriteQueue_WriteFailed(object? sender, Exception exception) =>
        _ = Dispatcher.BeginInvoke(() => FooterStatusText.Text = $"Écriture dataset : {exception.Message}");

    protected override void OnClosed(EventArgs e)
    {
        _closing = true;
        _windowLifetime.Cancel();
        StopReplay();
        _exerciseEngine.StopRun();
        _visualTimer.Stop();
        ReleaseMouseLook();
        GameViewport.RenderFrame = null;
        GameViewport.Dispose();

        var unfinished = _captureState.Invalidate(_rawInput.TimestampNow(), "application_closed");
        if (unfinished is not null)
        {
            if (_writeQueue is not null && !_writeQueue.TryEnqueue(unfinished))
            {
                var invalidTrial = unfinished with
                {
                    Status = TrialStatus.Invalid,
                    RejectionReason = "dataset_write_queue_overflow"
                };
                _repository.SaveTrialAsync(invalidTrial).GetAwaiter().GetResult();
            }
        }

        CursorConfinementLease.ForceRelease();
        _rawInput.DisposeAsync().AsTask().GetAwaiter().GetResult();
        _writeQueue?.DisposeAsync().AsTask().GetAwaiter().GetResult();
        _windowLifetime.Dispose();
        base.OnClosed(e);
    }

    private static int ParseInteger(string value, string name, int minimum, int maximum)
    {
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var result) ||
            result < minimum ||
            result > maximum)
        {
            throw new FormatException($"{name} doit être un entier entre {minimum} et {maximum}.");
        }

        return result;
    }

    private static int ParseComboInteger(ComboBox comboBox, string name, int minimum, int maximum)
    {
        var text = (comboBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? string.Empty;
        return ParseInteger(text, name, minimum, maximum);
    }

    private static double ParseDouble(string value, string name, double minimum, double maximum)
    {
        var valid = double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var result) ||
                    double.TryParse(value, NumberStyles.Float, CultureInfo.CurrentCulture, out result);
        if (!valid || result < minimum || result > maximum)
        {
            throw new FormatException($"{name} doit être compris entre {minimum} et {maximum}.");
        }

        return result;
    }

    private static double? ParseOptionalDouble(string? value, double minimum, double maximum)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }

        var trimmed = value.Trim();
        if (string.Equals(trimmed, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        var valid = double.TryParse(trimmed, NumberStyles.Float, CultureInfo.InvariantCulture, out var result) ||
                    double.TryParse(trimmed, NumberStyles.Float, CultureInfo.CurrentCulture, out result);
        if (!valid || !double.IsFinite(result) || result < minimum || result > maximum)
        {
            throw new FormatException($"La valeur '{trimmed}' doit être comprise entre {minimum} et {maximum}.");
        }

        return result;
    }

    private static int ParseIntegerOrDefault(string value, int fallback) =>
        int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var result) ? result : fallback;

    private static double ParseDoubleOrDefault(string value, double fallback)
    {
        if (double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var invariant))
        {
            return invariant;
        }

        return double.TryParse(value, NumberStyles.Float, CultureInfo.CurrentCulture, out var current)
            ? current
            : fallback;
    }

    private static string FindRepositoryRoot()
    {
        var processDir = Path.GetDirectoryName(Environment.ProcessPath);
        var candidates = new[] { processDir, AppContext.BaseDirectory, Environment.CurrentDirectory }
            .Where(path => !string.IsNullOrWhiteSpace(path))
            .Distinct(StringComparer.OrdinalIgnoreCase);

        foreach (var candidate in candidates)
        {
            var directory = new DirectoryInfo(candidate!);
            while (directory is not null)
            {
                if (File.Exists(Path.Combine(directory.FullName, "global.json")) ||
                    (Directory.Exists(Path.Combine(directory.FullName, "data")) &&
                     Directory.Exists(Path.Combine(directory.FullName, "ml"))))
                {
                    return directory.FullName;
                }

                directory = directory.Parent;
            }
        }

        return processDir ?? AppContext.BaseDirectory;
    }

    private void ShowError(string title, Exception exception) =>
        MessageBox.Show(this, exception.Message, title, MessageBoxButton.OK, MessageBoxImage.Error);

    private sealed record PendingTrialContext(
        string TaskType,
        Guid? ExerciseRunId,
        int ChainIndex,
        double StartYawDeg,
        double StartPitchDeg,
        double InitialVelXMmPerSec,
        double InitialVelYMmPerSec)
    {
        public static PendingTrialContext Empty { get; } = new(
            TrainingTaskTypes.FreeFlick,
            null,
            0,
            0d,
            0d,
            0d,
            0d);
    }
}
