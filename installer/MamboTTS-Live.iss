; MamboTTS Live — Inno Setup 6 Bilingual Installer Script (zh-CN / en-US)
; Build via: pwsh -File scripts/package.ps1 -Version 1.0.0

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\artifacts\release\portable-stage"
#endif
#ifndef OutDir
  #define OutDir "..\artifacts\release"
#endif

#define MyAppName "MamboTTS Live"
#define MyAppPublisher "TONY-All"
#define MyAppURL "https://github.com/TONY-All/MamboTTS-Live"
#define MyAppExeName "MamboTTS.exe"

[Setup]
AppId={{7D2C6D2E-4E9D-4F2C-9E3A-1D5B9C3E7A84}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\MamboTTS-Live
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
OutputDir={#OutDir}
OutputBaseFilename=MamboTTS-Live-v{#MyAppVersion}-win-x64-setup
SetupIconFile=..\src\desktop\MamboTTS.App\Assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=yes
UsePreviousLanguage=no
DisableProgramGroupPage=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "chinesesimplified"; MessagesFile: "Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
chinesesimplified.AdditionalOptions=附加选项：
chinesesimplified.CreateDesktopIcon=创建桌面快捷方式
chinesesimplified.AutoStartTask=开机自动启动并最小化到系统托盘
chinesesimplified.LaunchAfterInstall=启动 MamboTTS Live
chinesesimplified.KeepUserDataPrompt=是否保留用户数据（历史记录、发音词典与应用设置）？%n选择“否”将删除数据目录：

english.AdditionalOptions=Additional options:
english.CreateDesktopIcon=Create a desktop shortcut
english.AutoStartTask=Launch minimized to system tray at Windows startup
english.LaunchAfterInstall=Launch MamboTTS Live
english.KeepUserDataPrompt=Do you want to keep your user data (history, lexicon, and settings)?%nChoose "No" to delete:

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalOptions}"
Name: "autostart"; Description: "{cm:AutoStartTask}"; GroupDescription: "{cm:AdditionalOptions}"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Excludes: "portable.flag,README-便携版说明.txt,data\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "MamboTTS-Live"; ValueData: """{app}\{#MyAppExeName}"" --minimized"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchAfterInstall}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    DataDir := ExpandConstant('{localappdata}\MamboTTS-Live');
    if DirExists(DataDir) and (not UninstallSilent) then
    begin
      if MsgBox(
        ExpandConstant('{cm:KeepUserDataPrompt}') + #13#10 + DataDir,
        mbConfirmation, MB_YESNO
      ) = IDNO then
      begin
        DelTree(DataDir, True, True, True);
      end;
    end;
  end;
end;