; RONA PC 서버 Windows 설치 및 업그레이드 인스톨러 (Inno Setup 6)
; - 업그레이드/재설치 시 config.json, presets.json, runtime\cuda, outputs, 사용자 로그/캐시를 절대 덮어쓰거나 삭제하지 않습니다.
; - 설치 전 실행 중인 rona-pc-server / sd-server.exe / llama-server.exe 프로세스를 안전하게 종료합니다.

#ifndef AppVersion
  #define AppVersion "1.0.5"
#endif
#ifndef StageDir
  #define StageDir "..\release\rona-pc-server-v1.0.5"
#endif
#ifndef OutputDir
  #define OutputDir "..\release"
#endif
#ifndef OutputBaseName
  #define OutputBaseName "RONA-PC-Server-Setup-" + AppVersion
#endif

[Setup]
AppId={{8D6B2A4F-9C3E-4B18-A7F5-3E19D8C4A2B7}}
AppName=RONA PC 서버
AppVersion={#AppVersion}
AppVerName=RONA PC 서버 {#AppVersion}
AppPublisher=RONA
AppPublisherURL=https://github.com/Yun9409/rona-pc-server
AppSupportURL=https://github.com/Yun9409/rona-pc-server/releases
AppUpdatesURL=https://github.com/Yun9409/rona-pc-server/releases
DefaultDirName={localappdata}\Programs\RONA PC Server
DefaultGroupName=RONA PC 서버
UsePreviousAppDir=yes
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
UninstallDisplayName=RONA PC 서버
ChangesEnvironment=no

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "바탕화면에 바로가기 만들기"; GroupDescription: "추가 작업:"

[Files]
; 프로그램 본체만 덮어쓰기 설치합니다.
; config.json, presets.json, runtime\cuda, outputs, 로그/캐시 폴더는 패키지에 포함하지 않아 업그레이드·제거 시 그대로 보존됩니다.
Source: "{#StageDir}\dist\*"; DestDir: "{app}\dist"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\public\*"; DestDir: "{app}\public"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\scripts\*"; DestDir: "{app}\scripts"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\package.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\start.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\start.sh"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\RONA PC 서버"; Filename: "{app}\start.bat"; WorkingDir: "{app}"; Comment: "RONA PC 서버 실행"
Name: "{group}\RONA PC 서버 제거"; Filename: "{uninstallexe}"
Name: "{autodesktop}\RONA PC 서버"; Filename: "{app}\start.bat"; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "RONA PC 서버 실행"

[Run]
Filename: "{app}\start.bat"; WorkingDir: "{app}"; Description: "설치 완료 후 RONA PC 서버 실행"; Flags: nowait postinstall skipifsilent shellexec
Filename: "{app}\start.bat"; WorkingDir: "{app}"; Flags: nowait shellexec; Check: ShouldLaunchAfterSilentUpdate

[Code]
function HasCommandSwitch(const SwitchName: string): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    if CompareText(ParamStr(I), SwitchName) = 0 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function ShouldLaunchAfterSilentUpdate: Boolean;
begin
  Result := WizardSilent and HasCommandSwitch('/LAUNCHSERVER');
end;

procedure StopRunningServerProcesses(const AppDir: string);
var
  EscapedDir: string;
  PsCmd: string;
  ResultCode: Integer;
begin
  if Trim(AppDir) = '' then Exit;
  EscapedDir := AppDir;
  StringChangeEx(EscapedDir, '''', '''''', True);

  PsCmd :=
    '$app = ''' + EscapedDir + '''; ' +
    '$appLow = $app.TrimEnd(''\'').ToLowerInvariant(); ' +
    'try { ' +
    '  $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue; ' +
    '  foreach ($p in $procs) { ' +
    '    $name = [string]$p.Name; ' +
    '    $exe = [string]$p.ExecutablePath; ' +
    '    $cmd = [string]$p.CommandLine; ' +
    '    $exeLow = $exe.ToLowerInvariant(); ' +
    '    $cmdLow = $cmd.ToLowerInvariant(); ' +
    '    $isChild = ($name -ieq ''sd-server.exe'' -or $name -ieq ''llama-server.exe'') -and ($exeLow.StartsWith($appLow) -or $cmdLow.Contains($appLow)); ' +
    '    $isServer = ($name -ieq ''node.exe'') -and $cmdLow.Contains(''server.mjs'') -and ($cmdLow.Contains($appLow) -or $cmdLow.Contains(''dist\server.mjs'') -or $cmdLow.Contains(''dist/server.mjs'')); ' +
    '    if ($isChild -or $isServer) { ' +
    '      Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue; ' +
    '    } ' +
    '  } ' +
    '  Start-Sleep -Milliseconds 700; ' +
    '} catch {}';

  Exec(
    ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "' + PsCmd + '"',
    '',
    SW_HIDE,
    ewWaitUntilTerminated,
    ResultCode
  );
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  StopRunningServerProcesses(ExpandConstant('{app}'));
end;

function InitializeUninstall(): Boolean;
begin
  StopRunningServerProcesses(ExpandConstant('{app}'));
  Result := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
  begin
    MsgBox(
      'RONA PC 서버 프로그램 파일이 제거되었습니다.' + #13#10 + #13#10 +
      '사용자 설정(config.json, presets.json), 번들 CUDA 런타임(runtime\cuda), 출력 파일 및 사용자 데이터는 안전하게 보존되었습니다.',
      mbInformation,
      MB_OK
    );
  end;
end;
