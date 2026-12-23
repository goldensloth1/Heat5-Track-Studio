// Heat 5 Track Studio.exe: starts setup\launch.ps1 (first-start set-up, updates, then the studio).
// Once the studio's own Python is set up (runtime\installed.txt) the launcher runs without a console window; the first start,
// and any start that fails, shows the console so the set-up progress and errors can be read.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Heat 5 Track Studio")]
[assembly: AssemblyProduct("Heat 5 Track Studio")]
[assembly: AssemblyDescription("Heat 5 Track Studio launcher")]
[assembly: AssemblyCopyright("FIGARO, MIT License")]

static class Launcher
{
    static string Quote(string s) { return "\"" + s.Replace("\"", "\\\"") + "\""; }

    // Windows PowerShell by its full path: some PCs have a PATH that lost its folder ("The system cannot find the file
    // specified"). Then PowerShell 7 (pwsh) if that is all there is, then whatever PATH finds.
    static string FindPowerShell()
    {
        string win = Environment.GetEnvironmentVariable("SystemRoot") ?? "C:\\Windows";
        string[] cands = {
            Path.Combine(win, "System32\\WindowsPowerShell\\v1.0\\powershell.exe"),
            Path.Combine(win, "Sysnative\\WindowsPowerShell\\v1.0\\powershell.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "PowerShell\\7\\pwsh.exe"),
        };
        foreach (var c in cands) if (File.Exists(c)) return c;
        foreach (var name in new[] { "powershell.exe", "pwsh.exe" })
            foreach (var dir in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';'))
            {
                try { var c = Path.Combine(dir.Trim().Trim('"'), name); if (File.Exists(c)) return c; } catch { }
            }
        return null;
    }

    static int Run(string ps1, string args, bool visible)
    {
        string shell = FindPowerShell();
        if (shell == null) throw new FileNotFoundException("Windows PowerShell was not found on this PC.");
        var psi = new ProcessStartInfo(shell,
            "-NoProfile -ExecutionPolicy Bypass -File " + Quote(ps1) + args);
        psi.UseShellExecute = false;
        psi.CreateNoWindow = !visible;
        psi.WorkingDirectory = Path.GetDirectoryName(Path.GetDirectoryName(ps1));
        if (visible) psi.EnvironmentVariables["H5TS_PAUSE_ON_ERROR"] = "1";
        using (var p = Process.Start(psi))
        {
            p.WaitForExit();
            return p.ExitCode;
        }
    }

    [STAThread]
    static int Main(string[] argv)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string ps1 = Path.Combine(root, "setup\\launch.ps1");
        if (!File.Exists(ps1))
        {
            MessageBox.Show("setup\\launch.ps1 is missing next to this program.\n\nUnzip the whole Heat 5 Track Studio folder and start it again.",
                "Heat 5 Track Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        string args = "";
        foreach (var a in argv) args += " " + Quote(a);
        bool ready = File.Exists(Path.Combine(root, "runtime\\installed.txt"));
        try
        {
            if (ready && Run(ps1, args, false) == 0) return 0;
            return Run(ps1, args, true);       // first start (set-up) or a failed start: show what happens
        }
        catch (Exception e)
        {
            MessageBox.Show("Could not start Windows PowerShell:\n" + e.Message + "\n\nThe studio needs Windows PowerShell, which comes with Windows. "
                + "If it was removed, turn it back on in Settings > System > Optional features (or Windows Features), "
                + "or install PowerShell 7 from Microsoft, then start the studio again.", "Heat 5 Track Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
