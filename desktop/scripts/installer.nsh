# Older updaters could leave a PyInstaller worker running after Electron exited.
# Check before uninstalling anything, including elevated and silent updates.
!macro customInit
  Push $0
  Push $1
  brahmaWaitStart:
    StrCpy $1 12
  brahmaWait:
    ${nsProcess::FindProcess} "brahma-backend.exe" $0
    StrCmp $0 0 0 brahmaReady
    Sleep 500
    IntOp $1 $1 - 1
    IntCmp $1 0 brahmaLocked brahmaLocked brahmaWait
  brahmaLocked:
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "The Brahma Desk service is still running. Close Brahma Desk and choose Retry. If the app is already closed, end brahma-backend.exe in Task Manager first." /SD IDCANCEL IDRETRY brahmaWaitStart
    SetErrorLevel 1618
    Quit
  brahmaReady:
    Pop $1
    Pop $0
!macroend

!macro customWelcomePage
  !define MUI_WELCOMEPAGE_TITLE "Welcome to Brahma Desk"
  !define MUI_WELCOMEPAGE_TEXT "Your local AI workspace.$\r$\n$\r$\nSet up private chats, searchable documents and personal memory on this PC.$\r$\n$\r$\nChoose where to install the app next. You can select a model and storage folders after launch."
  !define MUI_PAGE_CUSTOMFUNCTION_PRE BrahmaSkipUpdate
  !define MUI_PAGE_CUSTOMFUNCTION_SHOW BrahmaStart
  !define MUI_PAGE_CUSTOMFUNCTION_LEAVE BrahmaStop
  !insertmacro MUI_PAGE_WELCOME
  !define MUI_FINISHPAGE_TITLE "Brahma Desk is ready"
  !define MUI_FINISHPAGE_TEXT "Open Brahma Desk to choose a local model or return to your workspace."

  Var OrbitFrame
  Var OrbitOld
  Function BrahmaSkipUpdate
    ${If} ${isUpdated}
      Abort
    ${EndIf}
  FunctionEnd

  Function BrahmaStart
    StrCpy $OrbitFrame 0
    System::Call 'user32::SystemParametersInfo(i 0x1042, i 0, *i .r0, i 0)'
    StrCmp $0 0 done
    Push $OUTDIR
    SetOutPath "$PLUGINSDIR"
    File "${BUILD_RESOURCES_DIR}\orbit\frame*.bmp"
    Pop $0
    SetOutPath "$0"
    GetFunctionAddress $0 BrahmaTick
    nsDialogs::CreateTimer $0 65
    done:
  FunctionEnd

  Function BrahmaTick
    IntOp $OrbitFrame $OrbitFrame + 1
    IntOp $OrbitFrame $OrbitFrame % 60
    StrCpy $OrbitOld $mui.WelcomePage.Image.Bitmap
    ${NSD_SetStretchedImage} $mui.WelcomePage.Image "$PLUGINSDIR\frame$OrbitFrame.bmp" $mui.WelcomePage.Image.Bitmap
    ${NSD_FreeImage} $OrbitOld
  FunctionEnd

  Function BrahmaStop
    GetFunctionAddress $0 BrahmaTick
    nsDialogs::KillTimer $0
  FunctionEnd
!macroend

# The assisted wizard already shows its directory page for ordinary installs.
# Updates skip that page. Supply it only for interactive updates and restore
# the builder's destination sanitizer before the install step.
!macro customPageAfterChangeDir
  !undef MUI_PAGE_CUSTOMFUNCTION_PRE
  !define MUI_PAGE_CUSTOMFUNCTION_PRE BrahmaUpdateDirectory
  !define MUI_DIRECTORYPAGE_TEXT_TOP "Keep the current location or browse to another drive. Your chats, settings and model folders stay in place."
  !insertmacro MUI_PAGE_DIRECTORY
  !define MUI_PAGE_CUSTOMFUNCTION_PRE instFilesPre
  Function BrahmaUpdateDirectory
    ${IfNot} ${isUpdated}
      Abort
    ${EndIf}
  FunctionEnd
!macroend

!macro customInstall
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
  nsExec::ExecToLog 'ie4uinit.exe -show'
!macroend
