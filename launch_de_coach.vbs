Set shell = CreateObject("WScript.Shell")
pyExe = "D:\DeutschApp\deutsch_windows_bundle\videos1\.venv\Scripts\pythonw.exe"
scriptPath = "D:\DeutschApp\deutsch_windows_bundle\videos1\scripts\launch_app.py"
shell.Run """" & pyExe & """ """ & scriptPath & """", 0, False
