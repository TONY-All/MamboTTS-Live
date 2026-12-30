using MamboTTS.App.Services;
using Microsoft.UI.Xaml;

namespace MamboTTS.App;

public partial class App : Microsoft.UI.Xaml.Application
{
    private SingleInstanceGuard? _singleInstance;
    private MainWindow? _window;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        _singleInstance = new SingleInstanceGuard();
        if (!_singleInstance.IsFirstInstance)
        {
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
