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

    static int Run(string ps1, string args, bool visible)
    {
        var psi = new ProcessStartInfo("powershell.exe",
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
            MessageBox.Show("Could not start Windows PowerShell:\n" + e.Message, "Heat 5 Track Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
