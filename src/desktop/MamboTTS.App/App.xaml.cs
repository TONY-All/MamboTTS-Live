using MamboTTS.App.Services;
using MamboTTS.Infrastructure.Logging;
using MamboTTS.Infrastructure.Updates;
using Microsoft.UI.Xaml;

namespace MamboTTS.App;

public partial class App : Microsoft.UI.Xaml.Application
{
    private SingleInstanceGuard? _singleInstance;
    private MainWindow? _window;

    public App()
    {
        InitializeComponent();
        UnhandledException += (_, e) =>
        {
            AppLogger.Error("App.UnhandledException", e.Message, e.Exception);
        };
        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
        {
            AppLogger.Error("AppDomain.UnhandledException", $"IsTerminating={e.IsTerminating}", e.ExceptionObject as Exception);
        };
        TaskScheduler.UnobservedTaskException += (_, e) =>
        {
            AppLogger.Error("TaskScheduler.Unobserved", "Unobserved task exception", e.Exception);
        };
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        AppLogger.Info("App", $"Starting MamboTTS Live v{UpdateCheckerService.CurrentVersionString} (PID={Environment.ProcessId})");
        _singleInstance = new SingleInstanceGuard();
        if (!_singleInstance.IsFirstInstance)
        {
            AppLogger.Info("App", "Second instance detected; forwarding focus to existing window.");
            SingleInstanceGuard.NotifyExistingInstance();
            Environment.Exit(0);
            return;
        }

        bool startMinimized = Environment.GetCommandLineArgs().Any(a => a.Equals("--minimized", StringComparison.OrdinalIgnoreCase));
        _window = new MainWindow(_singleInstance, startMinimized);
        _singleInstance.StartListening();
        if (!startMinimized)
        {
            _window.Activate();
        }
    }
}
