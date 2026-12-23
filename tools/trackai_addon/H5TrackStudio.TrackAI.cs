// H5 Track Studio AI (Heat 5 Track Studio 2, 2026-12-21): an H5 Core plugin that ships inside every studio track's mod folder at
// H5TrackLoader\plugins\H5TrackStudio.TrackAI.dll (same file in every track mod: H5 Core sees no clash when size + mtime match).
// H5 Core starts it through Plugin.Start() (rule 2 of the modder's guide); Harmony = H5TL.Harmony, which H5 Core resolves.
// It reads every Tracks/<id>_ui/slot.txt and, for races on that track id, sets Heat 5's per-track AI object
// (D2DConvertedDataWarehouse.AI: float fields, bool fields as 0 / 1) from its "ai.<field> = <number>" lines: Harmony postfix on
// MGIProviderManager.adjust_ai_settings, the last step before the AI object goes to the native sim. Other tracks are untouched.
// 2.1.0 (2026-12-22): "field_max = N" caps the race field on a track whose pit lane fits fewer stalls (CarList.SetParticipants prefix,
// AI cars taken off the end of the list, players kept, never online). 2.2.0: "setup.gear_scale = x" scales the final drive of the
// player's base setups and the AI cars' setups (GetSetupByCarNumber) for this track's top speed.
// 2.3.0 (2026-12-23): the player's setups are scaled in the garage's list after GarageSetupManager.load filled it. 2.2.0 patched
// CarDataProvider.GetDefaultPlayerSetup and crashed every race load. NEVER patch a method that RETURNS a big struct (GarageSetup is
// 196 bytes): on Heat 5's Mono, Harmony's patched copy mixes up the hidden return buffer and 'this'. void + out / ref is fine.
// 2.4.0 (2026-12-23): "laps.scale" / "laptime.scale": the base track's per-lap numbers (laps on a tank and a set of tires, the
// speed rating's lap times) for this track's lap: postfix on MGIProviderManager.add_track_info_objects, on this race's own copies.
// 2.5.0: gearing and field size are H5 Core settings now (rear_end.<series>, max_cars in slot.txt), so most tracks ship no dll. What is
// hooked depends on the lines the installed tracks' slot.txt files have: none of them = no hook at all. setup.gear_scale and field_max
// are still read for tracks built with 1.0.1 - 1.0.5.
// Nothing here touches a Unity object at start (Heat 5 quits when a mod does that at Doorstop time).
// (From the first studio's H5 Track AI add-on 1.0.0; the values set are absolute, so running both changes nothing twice.)
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using D2DConvertedDataWarehouse;
using HarmonyLib;
using MGI;
using NHostData;

// H5 Core: when two mods bring different copies of a loader dll, the newest version wins (raise it with every change)
[assembly: AssemblyVersion("2.5.0.0")]
[assembly: AssemblyFileVersion("2.5.0.0")]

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
        static string s_dir, s_tracks;

        public static void Log(string s)
        {
            try { File.AppendAllText(Path.Combine(s_dir, "H5TrackStudio.TrackAI.log"), DateTime.Now.ToString("HH:mm:ss.fff") + " " + s + "\r\n"); }
            catch { }
        }

        public static void Install(string dir)
        {
            s_dir = dir;
            try { File.WriteAllText(Path.Combine(s_dir, "H5TrackStudio.TrackAI.log"), ""); } catch { }
            try
            {
                // plugins\ (or a sub-folder of it) -> up to the game folder (the one with NASCARHeat5_Data)
                string game = dir;
                while (game != null && !Directory.Exists(Path.Combine(game, "NASCARHeat5_Data")))
                    game = Path.GetDirectoryName(game);
                if (game == null)
                    game = Path.GetDirectoryName(Path.GetDirectoryName(dir));
                s_tracks = Path.Combine(game, Path.Combine("NASCARHeat5_Data", Path.Combine("StreamingAssets", Path.Combine("PC", Path.Combine("AssetBundles", "Tracks")))));
                Log("H5 Track Studio AI 2.5.0 starting, tracks folder " + s_tracks);
                bool ai_ = Any("ai."), laps_ = Any("laps.scale") || Any("laptime.scale"), field_ = Any("field_max"), gear_ = Any("setup.gear_scale");
                if (!ai_ && !laps_ && !field_ && !gear_)
                {
                    Log("no installed track needs this plugin - nothing hooked");
                    return;
                }
                Type pm = Type.GetType("MGIProviderManager, Assembly-CSharp");
                MethodInfo m = pm != null ? pm.GetMethod("adjust_ai_settings", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public) : null;
                Harmony h = new Harmony("h5trackstudio.trackai");
                if (ai_ && m != null && m.ReturnType == typeof(void))
                {
                    h.Patch(m, null, new HarmonyMethod(typeof(Main).GetMethod("After", BindingFlags.Static | BindingFlags.NonPublic)));
                    Log("hooked MGIProviderManager.adjust_ai_settings");
                }
                else if (ai_)
                    Log("adjust_ai_settings not found - passing and AI grip stay the base track's");
                MethodInfo ti = !laps_ || pm == null ? null : pm.GetMethod("add_track_info_objects", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
                if (ti != null && ti.ReturnType == typeof(void))
                {
                    h.Patch(ti, null, new HarmonyMethod(typeof(Main).GetMethod("AfterTrackInfo", BindingFlags.Static | BindingFlags.NonPublic)));
                    Log("hooked MGIProviderManager.add_track_info_objects (per-lap numbers)");
                }
                else if (laps_)
                    Log("add_track_info_objects not found - fuel, tire and rating numbers stay the base track's");
                // field cap (slot.txt field_max = N, a pit lane with fewer stalls than a full field): every race's car list goes through
                // CarList.SetParticipants (career, championship, quick race), right after the race's event is set
                MethodInfo sp = !field_ ? null : typeof(CarList).GetMethod("SetParticipants", BindingFlags.Instance | BindingFlags.Public);
                if (sp != null)
                {
                    h.Patch(sp, new HarmonyMethod(typeof(Main).GetMethod("BeforeParticipants", BindingFlags.Static | BindingFlags.NonPublic)), null);
                    Log("hooked CarList.SetParticipants (field cap)");
                }
                else if (field_)
                    Log("CarList.SetParticipants not found - no field cap");
                if (!gear_)
                    return;
                // gearing (slot.txt setup.gear_scale): the player's base setups and the AI cars' setups come from the base track's data;
                // their final drive is scaled for this track's top speed (a setup the player saved stays theirs)
                MethodInfo dp = typeof(GarageSetupManager).GetMethod("load", BindingFlags.Instance | BindingFlags.NonPublic, null, new Type[] { typeof(int) }, null);
                MethodInfo ai = null;
                foreach (MethodInfo mi in typeof(CarDataProvider).GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
                    if (mi.Name.EndsWith("GetSetupByCarNumber"))
                        ai = mi;
                if (dp != null && dp.ReturnType != typeof(void))
                    dp = null;
                if (ai != null && ai.ReturnType != typeof(void))
                    ai = null;
                if (dp != null)
                    h.Patch(dp, null, new HarmonyMethod(typeof(Main).GetMethod("AfterSetupsLoaded", BindingFlags.Static | BindingFlags.NonPublic)));
                if (ai != null)
                    h.Patch(ai, null, new HarmonyMethod(typeof(Main).GetMethod("AfterAISetup", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("gearing hooks: player base setups " + (dp != null ? "yes" : "NOT FOUND") + ", AI setups " + (ai != null ? "yes" : "NOT FOUND"));
            }
            catch (Exception e)
            {
                Log("install failed: " + e);
            }
        }

        // does any installed track's slot.txt have a line whose key starts like this?
        static bool Any(string key)
        {
            if (!Directory.Exists(s_tracks))
                return false;
            foreach (string d in Directory.GetDirectories(s_tracks, "*_ui"))
            {
                string f = Path.Combine(d, "slot.txt");
                if (!File.Exists(f))
                    continue;
                foreach (string raw in File.ReadAllLines(f))
                    if (raw.TrimStart().StartsWith(key, StringComparison.Ordinal))
                        return true;
            }
            return false;
        }

        static string CurrentTrack()
        {
            MGIOptionsHub hub = MGIOptionsHub.GetGlobal();
            IEventInfo ev = hub != null ? hub.GetEventInfo() : null;
            return ev != null && ev.track != null ? ev.track.resourceId : null;
        }

        static float Scale(string id, string key)
        {
            float x;
            string v = SlotValue(id, key);
            return v != null && float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out x) && x > 0.05f && x < 20f ? x : 1f;
        }

        // The numbers of the base track that are counted per lap. physimpl uses the "desired" laps per tank / set of tires as they are
        // for the AI's pit plan and the fuel estimate, and recorded / desired as a ratio for the player's burn and wear: both are
        // scaled, so the ratio stays. The objects are made new for every race.
        static void AfterTrackInfo(CValueFileObjectCollectionProvider dst)
        {
            try
            {
                string id = CurrentTrack();
                if (id == null || dst == null)
                    return;
                float k = Scale(id, "laps.scale"), t = Scale(id, "laptime.scale");
                if (k == 1f && t == 1f)
                    return;
                IValueFileObjectCollectionProvider src = dst;
                Physics p = src.GetTrackInfoObject("Physics") as Physics;
                AI ai = src.GetTrackInfoObject("AI") as AI;
                if (p != null)
                {
                    float was = p.blackbox_desired_laps_per_fuel;
                    Mul(ref p.blackbox_recorded_laps_per_fuel, k);
                    Mul(ref p.blackbox_desired_laps_per_fuel, k);
                    Mul(ref p.blackbox_recorded_laps_per_set_of_tires, k);
                    Mul(ref p.blackbox_desired_laps_per_set_of_tires, k);
                    Mul(ref p.spotter_time_to_beat, t);
                    Log(id + ": laps per tank " + was.ToString("0.#", CultureInfo.InvariantCulture) + " -> "
                        + p.blackbox_desired_laps_per_fuel.ToString("0.#", CultureInfo.InvariantCulture) + ", rating lap times x"
                        + t.ToString("0.###", CultureInfo.InvariantCulture) + ", engine " + p.engine_name + ", body " + p.body_name);
                }
                if (ai != null)
                {
                    Mul(ref ai.tirewear_25_lap, k);
                    Mul(ref ai.laps_per_tank, k);
                    Mul(ref ai.fuel_per_lap, 1f / k);
                }
                foreach (string n in new string[] { "AIEasySimCup", "AIMediumSimCup", "AIHardSimCup" })
                {
                    SkillTable st = src.GetTrackInfoObject(n) as SkillTable;
                    if (st != null)
                        Mul(ref st.speedrating_laptime_override, t);
                }
            }
            catch (Exception e) { Log("per-lap numbers error: " + e.Message); }
        }

        static void Mul(ref float v, float k)
        {
            if (v > 0f)                              // -1 = not set
                v *= k;
        }

        static string s_gsId;
        static float s_gs = 1f;
        static DateTime s_gsAt;

        // setup.gear_scale of the current track (1 = none), read at most every 5 s
        static float GearScale()
        {
            string id = CurrentTrack();
            if (id == null)
                return 1f;
            if (id == s_gsId && (DateTime.Now - s_gsAt).TotalSeconds < 5)
                return s_gs;
            float g = 1f;
            string v = SlotValue(id, "setup.gear_scale");
            float x;
            if (v != null && float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out x) && x > 0.5f && x < 2f)
                g = x;
            s_gsId = id;
            s_gs = g;
            s_gsAt = DateTime.Now;
            return g;
        }

        static int s_gearLogged;

        static void Gear(ref GarageSetup s, float g, string who)
        {
            float before = s.rear_end_ratio;
            s.rear_end_ratio = before * g;
            if (s_gearLogged++ < 4)
                Log(s_gsId + ": " + who + " final drive " + before.ToString("0.###", CultureInfo.InvariantCulture) + " -> "
                    + s.rear_end_ratio.ToString("0.###", CultureInfo.InvariantCulture) + " (gear_scale " + g.ToString("0.###", CultureInfo.InvariantCulture) + ")");
        }

        static void AfterSetupsLoaded(GarageSetupManager __instance)
        {
            try
            {
                float g = GearScale();
                if (g != 1f)
                    GearGarage(__instance, g);
            }
            catch (Exception e) { Log("gearing error: " + e.Message); }
        }

        // the garage's setup list: the recommended setups (Slot.Max), and the custom slots as long as they still hold the base track's
        // final drive (= nothing saved there yet; the game fills Race from the first recommended setup and Qualify from the last)
        static void GearGarage(GarageSetupManager mgr, float g)
        {
            FieldInfo fp = typeof(GarageSetupManager).GetField("m_player", BindingFlags.Instance | BindingFlags.NonPublic);
            Array players = fp != null ? fp.GetValue(mgr) as Array : null;
            if (players == null)
            {
                Log("garage setups not found - player gearing unchanged");
                return;
            }
            foreach (object p in players)
            {
                FieldInfo fs = p.GetType().GetField("setups", BindingFlags.Instance | BindingFlags.Public);
                List<GarageSetupManager.EditorInfo> l = fs != null ? fs.GetValue(p) as List<GarageSetupManager.EditorInfo> : null;
                if (l == null)
                    continue;
                bool any = false;
                float first = 0f, last = 0f;
                foreach (GarageSetupManager.EditorInfo e in l)
                    if (e.slot == GarageSetupWarehouse.Slot.Max)
                    {
                        last = e.setup.rear_end_ratio;
                        if (!any)
                            first = last;
                        any = true;
                    }
                foreach (GarageSetupManager.EditorInfo e in l)
                {
                    float r = e.setup.rear_end_ratio;
                    if (e.slot == GarageSetupWarehouse.Slot.Max || (any && Math.Abs(r - (e.slot == GarageSetupWarehouse.Slot.Race ? first : last)) < 0.0005f))
                        Gear(ref e.setup, g, "player base setup");
                }
            }
        }

        static void AfterAISetup(ref GarageSetup setup, int car_idx)
        {
            try
            {
                float g = GearScale();
                if (g == 1f)
                    return;
                CarList cl = CarList.GetGlobal();
                if (cl != null && cl[car_idx] != null && cl[car_idx].IsPlayerCar())
                    return;                            // the player's race setup is their garage setup (already geared)
                Gear(ref setup, g, "AI setup");
            }
            catch (Exception e) { Log("gearing error: " + e.Message); }
        }

        static string SlotValue(string id, string key)
        {
            try
            {
                if (id == null || !Directory.Exists(s_tracks))
                    return null;
                string f = Path.Combine(Path.Combine(s_tracks, id.ToLowerInvariant() + "_ui"), "slot.txt");
                if (!File.Exists(f))
                    return null;
                foreach (string raw in File.ReadAllLines(f))
                {
                    string line = raw.Trim();
                    int eq = line.IndexOf('=');
                    if (eq > 0 && line.Substring(0, eq).Trim() == key)
                        return line.Substring(eq + 1).Split('#')[0].Trim();
                }
            }
            catch { }
            return null;
        }

        // field_max of a track (0 = none)
        static int FieldMax(string id)
        {
            try
            {
                if (id == null || !Directory.Exists(s_tracks))
                    return 0;
                string f = Path.Combine(Path.Combine(s_tracks, id.ToLowerInvariant() + "_ui"), "slot.txt");
                if (!File.Exists(f))
                    return 0;
                foreach (string raw in File.ReadAllLines(f))
                {
                    string line = raw.Trim();
                    int eq = line.IndexOf('=');
                    int n;
                    if (eq > 0 && line.Substring(0, eq).Trim() == "field_max" && int.TryParse(line.Substring(eq + 1).Split('#')[0].Trim(), out n))
                        return n;
                }
            }
            catch { }
            return 0;
        }

        static void BeforeParticipants(List<CarEntry> participants)
        {
            try
            {
                if (participants == null)
                    return;
                string id = CurrentTrack();
                int max = FieldMax(id);
                if (max < 2 || participants.Count <= max)
                    return;
                foreach (CarEntry e in participants)
                    if (e != null && e.IsNetCar())
                        return;                                  // online: the host's field, never changed
                int before = participants.Count;
                for (int i = participants.Count - 1; i >= 0 && participants.Count > max; i--)
                {
                    CarEntry e = participants[i];
                    if (e != null && !e.IsPlayerCar() && !e.IsPaceCar())
                        participants.RemoveAt(i);
                }
                Log(id + ": field " + before + " -> " + participants.Count + " cars (field_max " + max + ", pit stalls)");
            }
            catch (Exception e)
            {
                Log("field cap error: " + e.Message);
            }
        }

        // id -> ai.* lines, read fresh for each race (a track installed while the game runs still counts)
        static Dictionary<string, List<KeyValuePair<string, string>>> ReadSlots()
        {
            var r = new Dictionary<string, List<KeyValuePair<string, string>>>();
            if (!Directory.Exists(s_tracks))
                return r;
            foreach (string d in Directory.GetDirectories(s_tracks, "*_ui"))
            {
                string f = Path.Combine(d, "slot.txt");
                if (!File.Exists(f))
                    continue;
                string id = null;
                var ai = new List<KeyValuePair<string, string>>();
                foreach (string raw in File.ReadAllLines(f))
                {
                    string line = raw.Trim();
                    int eq = line.IndexOf('=');
                    if (line.Length == 0 || line.StartsWith("#") || eq < 0)
                        continue;
                    string k = line.Substring(0, eq).Trim(), v = line.Substring(eq + 1).Trim();
                    if (k == "id")
                        id = v;
                    else if (k.StartsWith("ai."))
                        ai.Add(new KeyValuePair<string, string>(k.Substring(3).Trim(), v));
                }
                if (id != null && ai.Count > 0)
                    r[id] = ai;
            }
            return r;
        }

        static void After(AI dst)
        {
            try
            {
                if (dst == null)
                    return;
                string id = CurrentTrack();
                if (id == null)
                    return;
                List<KeyValuePair<string, string>> lines;
                if (!ReadSlots().TryGetValue(id, out lines))
                    return;
                List<string> done = new List<string>();
                foreach (KeyValuePair<string, string> kv in lines)
                {
                    FieldInfo fi = typeof(AI).GetField(kv.Key, BindingFlags.Instance | BindingFlags.Public);
                    float v;
                    if (fi == null || !float.TryParse(kv.Value.Split('#')[0].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out v))
                    {
                        Log(id + ": skipped ai." + kv.Key + " (no such AI field / not a number)");
                        continue;
                    }
                    if (fi.FieldType == typeof(float))
                    {
                        done.Add(kv.Key + " " + ((float)fi.GetValue(dst)).ToString("0.###", CultureInfo.InvariantCulture) + " -> " + v.ToString("0.###", CultureInfo.InvariantCulture));
                        fi.SetValue(dst, v);
                    }
                    else if (fi.FieldType == typeof(bool))
                    {
                        done.Add(kv.Key + " " + fi.GetValue(dst) + " -> " + (v != 0f));
                        fi.SetValue(dst, v != 0f);
                    }
                }
                if (done.Count > 0)
                    Log(id + ": " + string.Join(", ", done.ToArray()));
            }
            catch (Exception e)
            {
                Log("error: " + e.Message);
            }
        }
    }
}
