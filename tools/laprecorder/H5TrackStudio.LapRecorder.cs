// H5 Track Studio Lap Recorder (Heat 5 Track Studio, 2026-12-21): an H5 Core plugin the studio's "Test drive & teach the AI" puts in
// Mods\Track Studio Lap Recorder\H5TrackLoader\plugins\. On tracks made with the studio only (their Tracks\<id>_ui\slot.txt says
// "made_with = Heat 5 Track Studio..."), it records the player's car every physics step (Harmony postfix on
// MGIPhysXProvider.do_fixed_update: the rigid body Heat 5's own ghost recorder MGIGhostDataRecorder reads) and writes one file per
// completed lap (postfix on MGIProviderManager.notify_new_lap, player car only) to <game>\TrackStudioLaps\<track id>\:
//   # h5ts-lap 1, track=<id>, lap=<n>, game_time=<s>, measured=<s>, mode=<RaceMode>, min_speed=<m/s>, samples=<n>
//   t,x,y,z,vx,vy,vz          (Heat 5 world frame, 20 per second)
// The studio reads them back (studio/h5/driven.py). Nothing else in the game is changed; stock tracks are never recorded.
// Nothing here touches a Unity object at start (Heat 5 quits when a mod does that at Doorstop time).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using HarmonyLib;
using MGI;
using UnityEngine;

namespace H5TrackStudio.LapRecorder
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
            catch { }
        }

        static void OnLoad(object sender, AssemblyLoadEventArgs args) { Check(args.LoadedAssembly); }

        static void Check(Assembly a)
        {
            if (a.GetName().Name != "Assembly-CSharp" || System.Threading.Interlocked.Exchange(ref s_hooked, 1) == 1)
                return;
            Main.Install(s_dir);
        }
    }

    public static class Main
    {
        static string s_dir, s_tracks, s_laps;
        static readonly Dictionary<string, bool> s_studio = new Dictionary<string, bool>();
        static readonly StringBuilder s_buf = new StringBuilder(1 << 20);
        static string s_track;
        static int s_samples, s_step;
        static float s_t, s_minSpeed = 1e9f;
        static bool s_open;
        static readonly CultureInfo IC = CultureInfo.InvariantCulture;

        public static void Log(string s)
        {
            try { File.AppendAllText(Path.Combine(s_dir, "H5TrackStudio.LapRecorder.log"), DateTime.Now.ToString("HH:mm:ss.fff") + " " + s + "\r\n"); }
            catch { }
        }

        public static void Install(string dir)
        {
            s_dir = dir;
            try { File.WriteAllText(Path.Combine(s_dir, "H5TrackStudio.LapRecorder.log"), ""); } catch { }
            try
            {
                string game = dir;
                while (game != null && !Directory.Exists(Path.Combine(game, "NASCARHeat5_Data")))
                    game = Path.GetDirectoryName(game);
                if (game == null)
                    game = Path.GetDirectoryName(Path.GetDirectoryName(dir));
                s_tracks = Path.Combine(game, Path.Combine("NASCARHeat5_Data", Path.Combine("StreamingAssets", Path.Combine("PC", Path.Combine("AssetBundles", "Tracks")))));
                s_laps = Path.Combine(game, "TrackStudioLaps");
                Log("H5 Track Studio Lap Recorder 1.0.0 starting, laps go to " + s_laps);
                Harmony h = new Harmony("h5trackstudio.laprecorder");
                Type px = Type.GetType("MGIPhysXProvider, Assembly-CSharp");
                Type pm = Type.GetType("MGIProviderManager, Assembly-CSharp");
                const BindingFlags BF = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
                MethodInfo step = px != null ? px.GetMethod("do_fixed_update", BF) : null;
                MethodInfo lap = pm != null ? pm.GetMethod("notify_new_lap", BF) : null;
                if (step == null || lap == null)
                {
                    Log("do_fixed_update / notify_new_lap not found - not recording");
                    return;
                }
                h.Patch(step, null, new HarmonyMethod(typeof(Main).GetMethod("AfterStep", BindingFlags.Static | BindingFlags.NonPublic)));
                h.Patch(lap, null, new HarmonyMethod(typeof(Main).GetMethod("AfterLap", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("hooked MGIPhysXProvider.do_fixed_update + MGIProviderManager.notify_new_lap");
            }
            catch (Exception e)
            {
                Log("install failed: " + e);
            }
        }

        static bool IsStudioTrack(string id)
        {
            bool yes;
            if (s_studio.TryGetValue(id, out yes))
                return yes;
            yes = false;
            try
            {
                foreach (string d in Directory.GetDirectories(s_tracks, "*_ui"))
                {
                    string f = Path.Combine(d, "slot.txt");
                    if (!File.Exists(f))
                        continue;
                    bool idHit = false, studio = false;
                    foreach (string raw in File.ReadAllLines(f))
                    {
                        string line = raw.Trim();
                        int eq = line.IndexOf('=');
                        if (eq < 0 || line.StartsWith("#"))
                            continue;
                        string k = line.Substring(0, eq).Trim(), v = line.Substring(eq + 1).Trim();
                        if (k == "id" && v == id)
                            idHit = true;
                        if (k == "made_with" && v.StartsWith("Heat 5 Track Studio"))
                            studio = true;
                    }
                    if (idHit)
                    {
                        yes = studio;
                        break;
                    }
                }
            }
            catch { }
            s_studio[id] = yes;
            Log("track " + id + (yes ? ": made with the studio - recording the player's laps" : ": not a studio track - not recorded"));
            return yes;
        }

        static string TrackId()
        {
            MGIOptionsHub hub = MGIOptionsHub.GetGlobal();
            IEventInfo ev = hub != null ? hub.GetEventInfo() : null;
            return ev != null && ev.track != null ? ev.track.resourceId : null;
        }

        static void Reset()
        {
            s_buf.Length = 0;
            s_buf.Append("t,x,y,z,vx,vy,vz\n");
            s_samples = 0;
            s_step = 0;
            s_t = 0f;
            s_minSpeed = 1e9f;
        }

        static void AfterStep(object __instance)
        {
            try
            {
                if (!s_open)
                    return;
                MGIGameMaster gm = MGIGameMaster.GetGlobal();
                if (gm == null)
                    return;
                int car = gm.GetPlayerCar(0);
                if (car < 0)
                    return;
                Rigidbody rb = ((MGIPhysXProvider)__instance).GetRigidBody(car);
                if (rb == null)
                    return;
                float dt = Time.fixedDeltaTime;
                s_t += dt;
                if (s_step++ % 3 != 0)          // 59.94 Hz physics -> 20 samples a second
                    return;
                Vector3 p = rb.position, v = rb.velocity;
                float sp = v.magnitude;
                if (sp < s_minSpeed)
                    s_minSpeed = sp;
                s_buf.Append(s_t.ToString("0.###", IC)).Append(',')
                     .Append(p.x.ToString("0.###", IC)).Append(',').Append(p.y.ToString("0.###", IC)).Append(',').Append(p.z.ToString("0.###", IC)).Append(',')
                     .Append(v.x.ToString("0.###", IC)).Append(',').Append(v.y.ToString("0.###", IC)).Append(',').Append(v.z.ToString("0.###", IC)).Append('\n');
                s_samples++;
                if (s_samples > 20 * 60 * 15)    // 15 minutes without a lap line: drop it (parked in the pits)
                    Reset();
            }
            catch (Exception e)
            {
                Log("step error: " + e.Message);
                s_open = false;
            }
        }

        static void AfterLap(object __instance, int car, int lap, float time)
        {
            try
            {
                MGIGameMaster gm = MGIGameMaster.GetGlobal();
                if (gm == null || !gm.IsPlayerCar(car))
                    return;
                string id = TrackId();
                if (id == null || !IsStudioTrack(id))
                {
                    s_open = false;
                    return;
                }
                if (s_open && s_track == id && s_samples > 40)   // out laps from the pits are kept too: the studio sorts them out
                {
                    string dir = Path.Combine(s_laps, id);
                    Directory.CreateDirectory(dir);
                    string name = "lap_" + DateTime.Now.ToString("yyyyMMdd_HHmmss", IC) + "_" + lap.ToString(IC) + ".csv";
                    string head = "# h5ts-lap 1, track=" + id + ", lap=" + lap.ToString(IC) + ", game_time=" + time.ToString("0.###", IC)
                                  + ", measured=" + s_t.ToString("0.###", IC) + ", mode=" + PhysDLL.GetRaceMode() + ", min_speed="
                                  + s_minSpeed.ToString("0.##", IC) + ", samples=" + s_samples.ToString(IC) + "\n";
                    File.WriteAllText(Path.Combine(dir, name), head + s_buf.ToString());
                    Log(id + ": lap " + lap + " saved (" + s_t.ToString("0.00", IC) + " s, " + s_samples + " samples) -> " + name);
                }
                s_track = id;
                s_open = true;
                Reset();
            }
            catch (Exception e)
            {
                Log("lap error: " + e.Message);
            }
        }
    }
}
