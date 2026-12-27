// What H5 Core starts: H5TrackStudio.TrackAI.dll. H5 Core lists every type in a plugin (Assembly.GetTypes) before Unity is up, and the
// game loads its code with our AssemblyLoad handler listening. So: NO game, Unity or Harmony type here, not in a field, a base class or a
// method, and no exception out of the handler: either one leaves Heat 5 on a black screen. The plugin itself (H5TrackStudio.TrackAI.cs)
// is a resource in this dll, opened when Assembly-CSharp is there.
using System;
using System.IO;
using System.Reflection;

[assembly: AssemblyVersion("2.13.0.0")]
[assembly: AssemblyFileVersion("2.13.0.0")]

namespace H5TrackStudio.TrackAI
{
    public static class Plugin
    {
        static string s_dir;
        static int s_hooked;

        public static void Start()
        {
            try
            {
                s_dir = Path.GetDirectoryName(typeof(Plugin).Assembly.Location);
                AppDomain.CurrentDomain.AssemblyLoad += OnLoad;
                foreach (Assembly a in AppDomain.CurrentDomain.GetAssemblies())
                    Check(a);
            }
            catch (Exception e) { Failed(e); }
        }

        static void OnLoad(object sender, AssemblyLoadEventArgs args) { Check(args.LoadedAssembly); }

        static void Check(Assembly a)
        {
            try
            {
                if (a.GetName().Name != "Assembly-CSharp" || System.Threading.Interlocked.Exchange(ref s_hooked, 1) == 1)
                    return;
                byte[] b;
                using (Stream s = typeof(Plugin).Assembly.GetManifestResourceStream("core"))
                {
                    b = new byte[s.Length];
                    for (int n = 0; n < b.Length; )
                        n += s.Read(b, n, b.Length - n);
                }
                Assembly.Load(b).GetType("H5TrackStudio.TrackAI.Main").GetMethod("Install").Invoke(null, new object[] { s_dir });
            }
            catch (Exception e) { Failed(e); }
        }

        static void Failed(Exception e)
        {
            try { File.AppendAllText(Path.Combine(s_dir, "H5TrackStudio.TrackAI.log"), "not started, Heat 5 goes on without it: " + e + "\r\n"); }
            catch { }
        }
    }
}
