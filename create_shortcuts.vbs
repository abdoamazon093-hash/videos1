Set shell = CreateObject("WScript.Shell")

Set scStart = shell.CreateShortcut("C:\Users\DELL\Desktop\DE_Coach_Start.lnk")
scStart.TargetPath = "D:\DeutschApp\deutsch_windows_bundle\videos1\2_start_deutsch.bat"
scStart.WorkingDirectory = "D:\DeutschApp\deutsch_windows_bundle\videos1"
scStart.Save

Set scStop = shell.CreateShortcut("C:\Users\DELL\Desktop\DE_Coach_Stop.lnk")
scStop.TargetPath = "D:\DeutschApp\deutsch_windows_bundle\videos1\3_stop_deutsch.bat"
scStop.WorkingDirectory = "D:\DeutschApp\deutsch_windows_bundle\videos1"
scStop.Save

Set scBackup = shell.CreateShortcut("C:\Users\DELL\Desktop\DE_Coach_Backup.lnk")
scBackup.TargetPath = "D:\DeutschApp\deutsch_windows_bundle\videos1\4_backup_data.bat"
scBackup.WorkingDirectory = "D:\DeutschApp\deutsch_windows_bundle\videos1"
scBackup.Save
