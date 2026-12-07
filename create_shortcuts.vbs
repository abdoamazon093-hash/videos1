Set shell = CreateObject("WScript.Shell")
desktopDir = shell.SpecialFolders("Desktop")

Set sc = shell.CreateShortcut(desktopDir & "\DE Coach.lnk")
sc.TargetPath = "wscript.exe"
sc.Arguments = """D:\DeutschApp\deutsch_windows_bundle\videos1\launch_de_coach.vbs"""
sc.WorkingDirectory = "D:\DeutschApp\deutsch_windows_bundle\videos1"
sc.IconLocation = "D:\DeutschApp\deutsch_windows_bundle\videos1\static\icons\de_coach.ico,0"
sc.Description = "DE Coach - Deutsch All-in-One Platform"
sc.Save
