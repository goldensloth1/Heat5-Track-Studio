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
// 2.6.0 (2026-12-24): "night_lights = 1" (a night race): TimeOfDayToggle.do_awake prefix. The scene's night objects are replaced by
// five directional lights like those of Heat 5's own night tracks (which light layer 27), and materials named "...~lamp" glow at night.
// 2.8.0 (2026-12-25): "two_level = x z r; ...": both roads work where a lap crosses over itself (figure eights, bridges).
// 2.14.0 (2026-12-30): "menu_fit = 1": a long track name is made smaller in the list of the track select screen, so it stays on its button.
// 2.13.0 (2026-12-26): "pit_box_off = x z; ...": pit boxes that would stand on a car, on the road or in a building are not drawn.
// 2.12.0 (2026-12-26): "pit_mirror = 1 / 0": the stalls are on the right / left of pit road and the base track's on the other side: the
// player's pit crew works from there (the game's own mirrorPitBoxes switch, which came with the base).
// 2.11.0 (2026-12-26): "line_search = 1": AI cars turned round after the pits where the pit road leaves out a corner that turns back (Spa).
// 2.10.0 (2026-12-26): "ground_top = y": a track with more than 190 m of climb (Nordschleife: 293 m). Heat 5 looks for the ground from y = 100 down
// to y = -100 only; on such a track the ray starts at y instead.
// 2.9.0 (2026-12-26): 2.6 - 2.8 kept Heat 5 on a black screen at start. H5 Core lists all types of a plugin before Unity is up; ours had types
// made of the game's (a class on ID2DConvertedTrackData, Vector3 lists), so the game's code was loaded far too early, and the error that
// followed went out of the AssemblyLoad event into the game. Now Starter.cs is the plugin, without one game or Unity type, and carries
// this file's dll inside it. Every kind of hook is a class of its own and fails alone.
// 2.7.0 (2026-12-25): "dirt_track = 1": Cup, Xfinity and the Trucks race there too. The game has no Eldora data for Cup and Xfinity (null, the
// race never loads): they get its Truck data. And the track is filed as dirt whatever race H5 Core copied it from (type, driver ratings).
// Nothing here touches a Unity object at start (Heat 5 quits when a mod does that at Doorstop time).
// (From the first studio's H5 Track AI add-on 1.0.0; the values set are absolute, so running both changes nothing twice.)
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Reflection;
using D2DConvertedDataWarehouse;
using HarmonyLib;
using MGI;
using MGI.EventData;
using MGI.GameState;
using MGI.TrackData;
using MGI.Types;
using MGIGeom;
using NHostData;
using PhysType;
using UnityEngine;
using Physics = D2DConvertedDataWarehouse.Physics;

// H5 Core: when two mods bring different copies of a loader dll, the newest version wins (raise it with every change)
[assembly: AssemblyVersion("2.14.0.0")]
[assembly: AssemblyFileVersion("2.14.0.0")]

namespace H5TrackStudio.TrackAI
{
    public static class Main
    {
        static string s_dir, s_tracks;

        public static void Log(string s)
        {
            try { File.AppendAllText(Path.Combine(s_dir, "H5TrackStudio.TrackAI.log"), DateTime.Now.ToString("HH:mm:ss.fff") + " " + s + "\r\n"); }
            catch { }
        }

        delegate void Act();

        static void Alone(string what, Act a)
        {
            try { a(); }
            catch (Exception e) { Log(what + ": not hooked, the rest works on: " + e); }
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
                Log("H5 Track Studio AI 2.14.0 starting, tracks folder " + s_tracks);
                bool ai_ = Any("ai."), laps_ = Any("laps.scale") || Any("laptime."), field_ = Any("field_max"), gear_ = Any("setup.gear_scale"), night_ = Any("night_lights"), dirt_ = Any("dirt_track"), pitm_ = Any("pit_mirror"), boxo_ = Any("pit_box_off"), two_ = Any("two_level") || Any("ground_top"), line_ = Any("line_search"), menu_ = Any("menu_fit");
                if (!ai_ && !laps_ && !field_ && !gear_ && !night_ && !dirt_ && !two_ && !line_ && !pitm_ && !boxo_ && !menu_)
                {
                    Log("no installed track needs this plugin - nothing hooked");
                    return;
                }
                Type pm = Type.GetType("MGIProviderManager, Assembly-CSharp");
                MethodInfo m = pm != null ? pm.GetMethod("adjust_ai_settings", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public) : null;
                Harmony h = new Harmony("h5trackstudio.trackai");
                if (night_)
                    Alone("night", delegate { Night.HookNight(h); });
                if (dirt_)
                    Alone("dirt", delegate { DirtTracks.HookDirt(h); });
                if (two_)
                    Alone("levels", delegate { Levels.HookLevels(h); });
                if (pitm_)
                    Alone("pit crew side", delegate { PitSide.HookPitSide(h); });
                if (boxo_)
                    Alone("pit boxes", delegate { PitBoxOff.HookBoxes(h); });
                if (menu_)
                    Alone("menu names", delegate { MenuNames.HookNames(h); });
                if (line_)
                    Alone("line", delegate { LinePlace.HookLine(h); });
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

        internal static class PitBoxOff
        {
            // slot.txt pit_box_off = "x z; x z": the pit boxes whose middle is there are not drawn. Banners and the pit crew stay
            static string s_id;
            static List<Vector2> s_at = new List<Vector2>();

            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookBoxes(Harmony h)
            {
                MethodInfo m = typeof(MGI.Pitboxes.MGIPitboxDrawer).GetMethod("AddPitbox", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                if (m == null)
                {
                    Log("AddPitbox not found - all pit boxes stay");
                    return;
                }
                h.Patch(m, new HarmonyMethod(typeof(PitBoxOff).GetMethod("BeforeAdd", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("hooked MGIPitboxDrawer.AddPitbox (pit boxes left out)");
            }

            static bool BeforeAdd(MGI.Pitboxes.PitboxGraphics __0, Matrix4x4 __1)
            {
                try
                {
                    string id = CurrentTrack();
                    if (id != s_id)
                    {
                        s_id = id;
                        s_at.Clear();
                        string t = SlotValue(id, "pit_box_off");
                        foreach (string p in (t ?? "").Split(';'))
                        {
                            string[] q = p.Trim().Split(' ');
                            float x, z;
                            if (q.Length == 2 && float.TryParse(q[0], NumberStyles.Float, CultureInfo.InvariantCulture, out x)
                                && float.TryParse(q[1], NumberStyles.Float, CultureInfo.InvariantCulture, out z))
                                s_at.Add(new Vector2(x, z));
                        }
                        if (s_at.Count > 0)
                            Log(id + ": " + s_at.Count + " pit boxes left out");
                    }
                    for (int i = 0; i < s_at.Count; i++)
                    {
                        float dx = __1.m03 - s_at[i].x, dz = __1.m23 - s_at[i].y;
                        if (dx * dx + dz * dz < 1f)
                        {
                            if (__0 != null)
                                MGI.Pitboxes.PitboxLoader.ReleasePitboxGraphics(__0);
                            return false;
                        }
                    }
                }
                catch { }
                return true;
            }
        }

        internal static class MenuNames
        {
            // slot.txt menu_fit = 1 (any installed track): the button of the picked track grows by 40 units both ways and its text by as much as its
            // height, 42 %, so a name of over 320 units hung out of it. Names that fit keep their size, Heat 5's own too
            static readonly Dictionary<int, float> s_size = new Dictionary<int, float>();
            static FieldInfo s_title, s_anim;
            static bool s_told;

            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookNames(Harmony h)
            {
                Type t = Type.GetType("MGI.UI.Elements.MachElements.TrackSelectionMenuButton_N19, Assembly-CSharp");
                MethodInfo m = null;
                const BindingFlags f = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
                if (t != null)
                    foreach (MethodInfo mi in t.GetMethods(f))
                        if (mi.Name.EndsWith(".SetData") && mi.ReturnType == typeof(void))
                            m = mi;
                s_title = t == null ? null : t.GetField("m_title", f);
                s_anim = t == null ? null : t.GetField("m_overlaping_button_anim_sys", f);
                if (m == null || s_title == null || s_anim == null)
                {
                    Log("track list button not found - long names stay as they are");
                    return;
                }
                h.Patch(m, null, new HarmonyMethod(typeof(MenuNames).GetMethod("AfterName", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("hooked TrackSelectionMenuButton_N19.SetData (long track names)");
            }

            // how much smaller the text has to be: its width, the button's width and height
            internal static float Fit(float text, float w, float h)
            {
                if (!(text > 1f) || !(w > 60f) || !(h > 10f))
                    return 1f;
                float room = Mathf.Min((w + 40f - 28f) / ((h + 40f) / h), w - 28f);
                return text <= room ? 1f : Mathf.Max(0.45f, room / text);
            }

            static void AfterName(object __instance)
            {
                try
                {
                    Component text = s_title.GetValue(__instance) as Component, box = s_anim.GetValue(__instance) as Component;
                    if (text == null || box == null)
                        return;
                    Type t = text.GetType();
                    PropertyInfo size = t.GetProperty("fontSize"), words = t.GetProperty("text");
                    MethodInfo wide = t.GetMethod("GetPreferredValues", new Type[] { typeof(string) });
                    RectTransform r = box.GetComponent<RectTransform>();
                    if (size == null || words == null || wide == null || r == null)
                        return;
                    float own;
                    int id = text.GetInstanceID();
                    if (!s_size.TryGetValue(id, out own))
                        s_size[id] = own = (float)size.GetValue(text, null);
                    size.SetValue(text, own, null);              // the buttons are used again for other names
                    string name = words.GetValue(text, null) as string;
                    if (string.IsNullOrEmpty(name))
                        return;
                    float w = ((Vector2)wide.Invoke(text, new object[] { name })).x, k = Fit(w, r.sizeDelta.x, r.sizeDelta.y);
                    if (k < 1f)
                        size.SetValue(text, own * k, null);
                    if (k < 1f && !s_told)
                    {
                        s_told = true;
                        Log("track list: '" + name + "' is " + w.ToString("0", CultureInfo.InvariantCulture) + " wide on a button of " + r.sizeDelta.x.ToString("0", CultureInfo.InvariantCulture)
                            + " x " + r.sizeDelta.y.ToString("0", CultureInfo.InvariantCulture) + ": text x" + k.ToString("0.##", CultureInfo.InvariantCulture));
                    }
                }
                catch (Exception e)
                {
                    if (!s_told)
                        Log("track list names: " + e.Message);
                    s_told = true;
                }
            }
        }

        internal static class PitSide
        {
            // slot.txt pit_mirror = 1 / 0: ITrackInfo.mirrorPitBoxes of this track (pit crew animation, its cameras, the fuel side of the car)
            static readonly Dictionary<string, int> s_side = new Dictionary<string, int>();

            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookPitSide(Harmony h)
            {
                MethodInfo m = null;
                foreach (MethodInfo mi in typeof(TrackInfo).GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
                    if (mi.Name.EndsWith("get_mirrorPitBoxes") && mi.ReturnType == typeof(bool))
                        m = mi;
                if (m == null)
                {
                    Log("mirrorPitBoxes not found - the pit crew works from the base track's side");
                    return;
                }
                h.Patch(m, null, new HarmonyMethod(typeof(PitSide).GetMethod("AfterMirror", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("hooked TrackInfo.mirrorPitBoxes (side of the pit crew)");
            }

            static void AfterMirror(object __instance, ref bool __result)
            {
                try
                {
                    string id = ((ITrackInfo)__instance).resourceId;
                    int v;
                    if (id == null)
                        return;
                    if (!s_side.TryGetValue(id, out v))
                    {
                        string t = SlotValue(id, "pit_mirror");
                        v = t == "1" ? 1 : t == "0" ? 0 : -1;
                        s_side[id] = v;
                        if (v >= 0)
                            Log(id + ": pit crew side mirrored " + __result + " -> " + (v == 1));
                    }
                    if (v >= 0)
                        __result = v == 1;
                }
                catch { }
            }
        }

        internal static class LinePlace
        {
            // slot.txt line_search = 1: the pit road leaves out a corner in which the track turns back (Spa: the Bus Stop). While an AI car
            // is on pit road Heat 5 only moves its place on the racing line on, never past such a corner: the car comes out of the pits,
            // turns round and drives back to that corner against the race. The physics has a "look for the place again" switch for a car that
            // was put somewhere else; it is set here once, when the car leaves the pits, and the physics clears it itself. Only for the
            // physics dll of Heat 5 1.0 this was tried with (its time stamp and size; the Late Models have another), only through
            // Read / WriteProcessMemory, which fail instead of crashing, and only where the car's number is found where it has to be.
            const uint Stamp = 0x5ff77dfa, Image = 0xaf000;
            const long Cars = 0xa11e0;
            const int Number = 0xf18, Line = 0x8f8, First = 0x38, Again = 0x30;

            [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr GetModuleHandleW(string name);
            [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
            [DllImport("kernel32.dll")] static extern bool ReadProcessMemory(IntPtr p, IntPtr at, byte[] b, IntPtr n, out IntPtr done);
            [DllImport("kernel32.dll")] static extern bool WriteProcessMemory(IntPtr p, IntPtr at, byte[] b, IntPtr n, out IntPtr done);

            static string s_track;
            static bool s_on;
            static int s_said;

            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookLine(Harmony h)
            {
                MethodInfo m = null;
                Type br = typeof(CarList).Assembly.GetType("DLLBridge") ?? typeof(LinePlace);
                foreach (Type t in br.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic))
                    m = m ?? t.GetMethod("PitPhobLeavePitLane", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
                m = m ?? br.GetMethod("PitPhobLeavePitLane", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
                if (m == null || m.ReturnType != typeof(void))
                {
                    Log("PitPhobLeavePitLane not found - AI cars may turn round after the pits");
                    return;
                }
                h.Patch(m, null, new HarmonyMethod(typeof(LinePlace).GetMethod("AfterPits", BindingFlags.Static | BindingFlags.NonPublic)));
                Log("hooked PitPhobLeavePitLane (place on the racing line)");
            }

            static void AfterPits(int __0)
            {
                try
                {
                    string id = CurrentTrack();
                    if (id != s_track)
                    {
                        s_track = id;
                        s_on = SlotValue(id, "line_search") == "1";
                        s_said = 0;
                    }
                    if (!s_on)
                        return;
                    string e = Look(GetCurrentProcess(), GetModuleHandleW("physimpl.dll").ToInt64(), __0);
                    if (s_said++ < 3)
                        Log(id + ": car " + __0 + " out of the pits, place on the racing line: " + (e ?? "looked for again"));
                }
                catch (Exception e)
                {
                    s_on = false;
                    Log("line_search error, off: " + e.Message);
                }
            }

            static byte[] Read(IntPtr p, long at, int n)
            {
                byte[] b = new byte[n];
                IntPtr done;
                return at > 0x10000 && ReadProcessMemory(p, new IntPtr(at), b, new IntPtr(n), out done) && done.ToInt64() == n ? b : null;
            }

            /// null = done, else why not
            internal static string Look(IntPtr proc, long phys, int car)
            {
                byte[] b = Read(proc, phys + 0x3c, 4);
                if (car < 0 || car > 47 || b == null)
                    return "no physics";
                long pe = phys + BitConverter.ToInt32(b, 0);
                byte[] st = Read(proc, pe + 8, 4), im = Read(proc, pe + 0x50, 4);
                if (st == null || im == null || BitConverter.ToUInt32(st, 0) != Stamp || BitConverter.ToUInt32(im, 0) != Image)
                    return "another physics dll, left alone";
                b = Read(proc, phys + Cars + 8 * car, 8);
                long ai = b == null ? 0 : BitConverter.ToInt64(b, 0);
                b = Read(proc, ai + Number, 4);
                if (b == null || BitConverter.ToInt32(b, 0) != car)
                    return "not an AI car";
                b = Read(proc, ai + Line, 8);
                long line = b == null ? 0 : BitConverter.ToInt64(b, 0);
                b = Read(proc, line + First, 8);
                if (b == null || Read(proc, BitConverter.ToInt64(b, 0), 0x78) == null)
                    return "no racing line";
                b = Read(proc, line + Again, 1);
                if (b == null || b[0] > 1)
                    return "not what it should be";
                IntPtr done;
                return WriteProcessMemory(proc, new IntPtr(line + Again), new byte[] { 1 }, new IntPtr(1), out done) ? null : "not written";
            }
        }

        static class Levels
        {
            // Where a lap crosses over itself (slot.txt two_level = x z r; x z r). Heat 5 finds the ground with a ray from y = 100: always the
            // upper road. Inside these circles the ray starts just above the car that asks instead, so both roads work. The car: the one
            // nearest to the point asked for; with two of them over each other, the one at the height of this wheel's last answer (kept in
            // the query's cookie). When a race loads, the game samples the heights row by row along the centre line, with no car there, and
            // drives the AI cars far from the player on that table: such a sample follows the height of the one before it (within 30 m).
            // Everywhere else, and on every other track, the game's own answer stays.
            static readonly List<Vector3> s_zones = new List<Vector3>();
            static readonly List<Vector3> s_cars = new List<Vector3>(64);
            static int s_carsFrame = -1, s_groundMask, s_levelErrors;
            static FieldInfo s_rco;
            static bool s_row;
            static float s_high = 100f;                            // where the ray starts: the game's own 100, or slot.txt ground_top
            static Vector3 s_rowAt;


            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookLevels(Harmony h)
            {
                MethodInfo q = typeof(MGITerrainProvider).GetMethod("perform_query", BindingFlags.Instance | BindingFlags.NonPublic);
                ConstructorInfo c = typeof(MGITerrainProvider).GetConstructor(Type.EmptyTypes);
                s_rco = typeof(MGIPhysXProvider).GetField("m_rco", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
                if (q == null || c == null || s_rco == null)
                {
                    Log("ground query not found - at a bridge every car gets the upper road, and ground over y = 100 is missing");
                    return;
                }
                h.Patch(c, null, new HarmonyMethod(typeof(Levels).GetMethod("AfterTerrain", BindingFlags.Static | BindingFlags.NonPublic)));
                h.Patch(q, new HarmonyMethod(typeof(Levels).GetMethod("BeforeGround", BindingFlags.Static | BindingFlags.NonPublic)), null);
                Log("hooked MGITerrainProvider (a road over a road, ground over y = 100)");
            }

            static void AfterTerrain()
            {
                s_zones.Clear();
                s_carsFrame = -1;
                s_row = false;
                s_high = 100f;
                try
                {
                    s_groundMask = 1 << LayerMask.NameToLayer("Terrain");
                    string id = CurrentTrack(), v = SlotValue(id, "two_level"), g = SlotValue(id, "ground_top");
                    float y;
                    if (g != null && float.TryParse(g, NumberStyles.Float, CultureInfo.InvariantCulture, out y) && y > 100f && y < 5000f)
                    {
                        s_high = y;
                        Log(id + ": the ground is looked for from y = " + y.ToString(CultureInfo.InvariantCulture));
                    }
                    if (v == null)
                        return;
                    foreach (string part in v.Split(';'))
                    {
                        string[] n = part.Trim().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                        float x, z, r;
                        if (n.Length == 3 && float.TryParse(n[0], NumberStyles.Float, CultureInfo.InvariantCulture, out x)
                            && float.TryParse(n[1], NumberStyles.Float, CultureInfo.InvariantCulture, out z)
                            && float.TryParse(n[2], NumberStyles.Float, CultureInfo.InvariantCulture, out r))
                            s_zones.Add(new Vector3(x, r, z));
                    }
                    Log(id + ": two roads over each other, " + s_zones.Count + " places");
                }
                catch (Exception e) { Log("two_level error: " + e.Message); }
            }

            static void ReadCars()
            {
                int f = Time.frameCount;
                if (f == s_carsFrame)
                    return;
                s_carsFrame = f;
                s_cars.Clear();
                MGIPhysXProvider p = MGIPhysXProvider.GetGlobal();
                System.Collections.IList l = p == null ? null : s_rco.GetValue(p) as System.Collections.IList;
                for (int i = 0; l != null && i < l.Count; i++)
                {
                    LCarPacket cp = p.GetCarPacket(i);
                    if (cp != null)
                        s_cars.Add(new Vector3(cp.model_f.pos.x, cp.model_f.pos.y, cp.model_f.pos.z));
                }
            }

            static bool BeforeGround(MGITerrainProvider __instance, ref TerrainHeightResult result, TerrainHeightQuery query, ref bool __result)
            {
                float high = s_high;
                if (s_zones.Count == 0 && high <= 100f)
                    return true;
                try
                {
                    bool inside = false, near = false;
                    for (int i = 0; i < s_zones.Count && !inside; i++)
                    {
                        float a = s_zones[i].x - query.x, b = s_zones[i].z - query.z, d = Mathf.Sqrt(a * a + b * b);
                        inside = d < s_zones[i].y;
                        near = near || d < s_zones[i].y + 40f;
                    }
                    bool level = inside || near;
                    if (!level && high <= 100f)
                        return true;
                    if (level)
                        ReadCars();
                    bool known = level && query.cur_cookie > 0;
                    float last = query.cur_cookie / 256f - 1000f, best = float.MaxValue, top = high;
                    for (int i = 0; level && i < s_cars.Count; i++)
                    {
                        float a = s_cars[i].x - query.x, b = s_cars[i].z - query.z, d = a * a + b * b;
                        if (d > 12.25f)
                            continue;
                        float s = known ? Mathf.Abs(s_cars[i].y - last) : d;
                        if (s < best) { best = s; top = s_cars[i].y + 1.5f; }
                    }
                    bool alone = level && best == float.MaxValue && !known;
                    if (best == float.MaxValue && known)
                        top = last + 1.5f;
                    else if (alone && s_row && (s_rowAt.x - query.x) * (s_rowAt.x - query.x) + (s_rowAt.z - query.z) * (s_rowAt.z - query.z) < 900f)
                        top = s_rowAt.y + 2.5f;
                    if (!inside)
                        top = high;
                    RaycastHit hit;
                    bool found = UnityEngine.Physics.Raycast(new Ray(new Vector3(query.x, top, query.z), Vector3.down), out hit, high + 100f, s_groundMask);
                    if (top < high && (!found || (alone && hit.point.y < top - 6.5f)))
                    {
                        // no ground at this level here (beside the road under a bridge): level on, never the deck above
                        float flat = top - (alone ? 2.5f : 2f);
                        if (alone)
                            s_rowAt = new Vector3(query.x, flat, query.z);
                        result = default(TerrainHeightResult);
                        result.new_cookie = Mathf.RoundToInt((flat + 1000f) * 256f);
                        result.height = flat;
                        result.normal = new Point3D(Vector3.up);
                        __result = true;
                        return false;
                    }
                    if (!found)
                    {
                        __result = false;
                        return false;
                    }
                    result = default(TerrainHeightResult);
                    if (alone)
                    {
                        s_row = true;
                        s_rowAt = new Vector3(query.x, hit.point.y, query.z);
                    }
                    result.new_cookie = inside ? Mathf.RoundToInt((hit.point.y + 1000f) * 256f) : -1;
                    result.height = hit.point.y;
                    result.normal = new Point3D(hit.normal);
                    MeshCollider mc = (query.flags & 4) != 0 ? hit.collider as MeshCollider : null;
                    if (mc != null)
                        {
                        int st = (int)__instance.GetSurfaceTypeForCollider(mc);
                        result.surface_type = st == (int)PhysType.SurfaceType.ST_INVALID ? 0 : st;
                    }
                    __result = true;
                    return false;
                }
                catch (Exception e)
                {
                    if (s_levelErrors++ < 5)
                        Log("two_level error: " + e.Message);
                    return true;
                }
            }
        }

        static class DirtTracks
        {
            // dirt tracks of ours: id -> the game's dirt track its tables come from
            static readonly Dictionary<string, string> s_dirt = new Dictionary<string, string>();

            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookDirt(Harmony h)
            {
                try
                {
                    foreach (string d in Directory.GetDirectories(s_tracks, "*_ui"))
                    {
                        string dir = Path.GetFileName(d), key = dir.Substring(0, dir.Length - 3);
                        string id = SlotValue(key, "id"), table = SlotValue(key, "dirt_data");
                        if (id != null && table != null && SlotValue(key, "dirt_track") == "1")
                            s_dirt[id] = table;
                    }
                    BindingFlags st = BindingFlags.Static | BindingFlags.NonPublic;
                    MethodInfo f = typeof(Finder).GetMethod("GetTrackData", BindingFlags.Static | BindingFlags.Public);
                    if (f != null)
                        h.Patch(f, null, new HarmonyMethod(typeof(DirtTracks).GetMethod("AfterFinder", st)));
                    int n = 0;
                    foreach (MethodInfo m in typeof(TrackInfo).GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
                    {
                        int dot = m.Name.LastIndexOf(".get_", StringComparison.Ordinal);
                        MethodInfo after = dot < 0 ? null : typeof(DirtTracks).GetMethod("After_" + m.Name.Substring(dot + 5), st);
                        if (after == null)
                            continue;
                        h.Patch(m, null, new HarmonyMethod(after));
                        n++;
                    }
                    Log("dirt tracks " + s_dirt.Count + ": hooked Finder.GetTrackData " + (f != null ? "yes" : "NOT FOUND") + ", track type " + n + " of 5");
                }
                catch (Exception e) { Log("dirt hooks error: " + e.Message); }
            }

            // Eldora's data as its Trucks have it, for Cup and Xfinity
            class TruckData : ID2DConvertedTrackData
            {
                readonly ID2DConvertedTrackData t;
                public TruckData(ID2DConvertedTrackData o) { t = o; }
                static LeagueType L(LeagueType lt) { return lt == LeagueType.DIRT ? lt : LeagueType.TRUCK; }
                public void TweakAI(AI o, LeagueType lt) { t.TweakAI(o, L(lt)); }
                public void TweakPhysics(Physics o, LeagueType lt) { t.TweakPhysics(o, L(lt)); }
                public SkillTable GetSkillTable(Skill s, LeagueType lt) { return t.GetSkillTable(s, L(lt)); }
                public ID2DLeagueSpecificTrackData GetLeagueSpecificTrackData(LeagueType lt) { return t.GetLeagueSpecificTrackData(L(lt)); }
            }

            static void AfterFinder(ref ID2DConvertedTrackData __result)
            {
                try
                {
                    string id = CurrentTrack(), table;
                    if (__result == null || id == null || !s_dirt.TryGetValue(id, out table) || table != "Eldora")
                        return;
                    __result = new TruckData(__result);
                    Log(id + ": Eldora's Truck data for " + MGIOptionsHub.GetGlobal().GetLeague());
                }
                catch (Exception e) { Log("dirt data error: " + e.Message); }
            }

            // as the game files its own dirt tracks: 0 = short and banked, 1 = longer (Eldora, Solebury, Richmond), 2 = road course; -1 = not ours
            static int Dirt(TrackInfo t)
            {
                string table;
                string id = s_dirt.Count == 0 || (object)t == null ? null : ((ITrackInfo)t).resourceId;
                if (id == null || !s_dirt.TryGetValue(id, out table))
                    return -1;
                return table == "Jefferson" ? 2 : table == "Eldora" || table == "Solebury" || table == "RichmondDirt" ? 1 : 0;
            }

            static void After_trackType(TrackInfo __instance, ref TrackType __result)
            {
                int k = Dirt(__instance);
                if (k >= 0)
                    __result = k == 2 ? TrackType.DIRT_ROAD : k == 1 ? TrackType.DIRT_LONG : TrackType.DIRT_SHORT;
            }

            static void After_driverRankingCategory(TrackInfo __instance, ref DriverRankingCategory __result)
            {
                int k = Dirt(__instance);
                if (k >= 0)
                    __result = k == 2 ? DriverRankingCategory.DRC_DIRT_ROAD : k == 1 ? DriverRankingCategory.DRC_DIRT_LONG : DriverRankingCategory.DRC_DIRT_SHORT;
            }

            static void After_highlineCategory(TrackInfo __instance, ref HighLineCategory __result)
            {
                if (Dirt(__instance) >= 0)
                    __result = HighLineCategory.HLC_DIRT;
            }

            static void After_preferredChassisType(TrackInfo __instance, ref TeamChassisType __result)
            {
                int k = Dirt(__instance);
                if (k >= 0)                              // the game itself makes "short track" of these for every series but Dirt
                    __result = (TeamChassisType)(k == 2 ? 11 : k == 1 ? 9 : 6);
            }

            static void After_careerTrackUpgradeType(TrackInfo __instance, ref CareerTrackUpgradeType __result)
            {
                int k = Dirt(__instance);
                if (k < 0)
                    return;
                MGIOptionsHub hub = MGIOptionsHub.GetGlobal();
                bool late = hub != null && hub.GetLeague() == LeagueType.DIRT;      // "banked" is an upgrade only the Dirt teams have
                __result = k == 2 ? CareerTrackUpgradeType.ROAD : k == 1 || !late ? CareerTrackUpgradeType.FLAT : CareerTrackUpgradeType.BANKED;
            }
        }

        static class Night
        {
            [MethodImpl(MethodImplOptions.NoInlining)]
            internal static void HookNight(Harmony h)
            {
                MethodInfo da = typeof(TimeOfDayToggle).GetMethod("do_awake", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
                if (da == null || da.ReturnType != typeof(void))
                {
                    Log("TimeOfDayToggle.do_awake not found - night tracks have no floodlights");
                    return;
                }
                h.Patch(da, new HarmonyMethod(typeof(Night).GetMethod("BeforeTimeOfDay", BindingFlags.Static | BindingFlags.NonPublic)), null);
                Log("hooked TimeOfDayToggle.do_awake (floodlights)");
            }

            // Heat 5's own night lights (Homestead): direction, intensity, colour; the first casts shadows
            static readonly float[][] LIGHTS = {
                new float[] { 0.761f, 0.066f, 0.094f, 0.639f, 1.2f, 0.86f, 0.90f, 0.93f },
                new float[] { 0.262f, -0.137f, -0.666f, 0.685f, 0.5f, 0.88f, 0.88f, 0.83f },
                new float[] { -0.657f, 0.681f, -0.283f, 0.159f, 0.5f, 0.88f, 0.88f, 0.83f },
                new float[] { -0.651f, 0.575f, 0.295f, -0.397f, 0.5f, 0.88f, 0.88f, 0.83f },
                new float[] { -0.321f, 0.419f, -0.639f, 0.559f, 0.5f, 0.88f, 0.88f, 0.83f } };

            static void BeforeTimeOfDay(TimeOfDayToggle __instance)
            {
                try
                {
                    string id = CurrentTrack();
                    if (id == null || SlotValue(id, "night_lights") != "1")
                        return;
                    FieldInfo f = typeof(TimeOfDayToggle).GetField("m_nightLights", BindingFlags.Instance | BindingFlags.NonPublic);
                    if (f == null)
                    {
                        Log(id + ": m_nightLights not found - no floodlights");
                        return;
                    }
                    GameObject[] old = f.GetValue(__instance) as GameObject[];
                    if (old != null)
                        foreach (GameObject o in old)
                            if (o != null)
                                o.SetActive(false);              // the base track's lamps stand where the base track is
                    GameObject root = new GameObject("TS_NightLights");
                    root.transform.SetParent(__instance.transform.parent, false);
                    for (int i = 0; i < LIGHTS.Length; i++)
                    {
                        float[] v = LIGHTS[i];
                        GameObject g = new GameObject("TS_NightLight" + i);
                        g.layer = 27;
                        g.transform.SetParent(root.transform, false);
                        g.transform.rotation = new Quaternion(v[0], v[1], v[2], v[3]);
                        Light l = g.AddComponent<Light>();
                        l.type = LightType.Directional;
                        l.intensity = v[4];
                        l.color = new Color(v[5], v[6], v[7], 0f);
                        l.bounceIntensity = 0f;
                        l.shadows = i == 0 ? LightShadows.Soft : LightShadows.None;
                        l.cullingMask = i == 0 ? ~1 : ~(1 | 1 << 9);
                    }
                    f.SetValue(__instance, new GameObject[] { root });      // the game switches it on and off with the hour
                    List<Material> lamps = new List<Material>();
                    foreach (MeshRenderer r in UnityEngine.Object.FindObjectsOfType<MeshRenderer>())
                        foreach (Material m in r.sharedMaterials)
                            if (m != null && m.name.EndsWith("~lamp", StringComparison.Ordinal) && !lamps.Contains(m))
                                lamps.Add(m);
                    __instance.TimeOfDayUpdateEvent += delegate(TimeOfDay t)
                    {
                        float e = t == TimeOfDay.NIGHT ? 1.6f : 0f;
                        foreach (Material m in lamps)
                            if (m != null)
                                m.SetColor("_EmissionColor", new Color(e, e, e, 1f));
                        Log(id + ": " + t + ", " + lamps.Count + " lamp materials");
                    };
                    Log(id + ": floodlights in place, " + (old != null ? old.Length : 0) + " night objects of the base track off");
                }
                catch (Exception e) { Log("floodlights error: " + e.Message); }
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
        // scaled, so the ratio stays, unless "laps.recorded" gives the recorded ones their own scale. The objects are made new for every race.
        static void AfterTrackInfo(CValueFileObjectCollectionProvider dst)
        {
            try
            {
                string id = CurrentTrack();
                if (id == null || dst == null)
                    return;
                float k = Scale(id, "laps.scale"), r = SlotValue(id, "laps.recorded") != null ? Scale(id, "laps.recorded") : k, t = Scale(id, "laptime.scale");
                if (MGIOptionsHub.GetGlobal().GetLeague() != LeagueType.DIRT)
                    t *= Scale(id, "laptime.stock");             // stock cars on a dirt track whose lap times are a late model's
                if (k == 1f && r == 1f && t == 1f)
                    return;
                IValueFileObjectCollectionProvider src = dst;
                Physics p = src.GetTrackInfoObject("Physics") as Physics;
                AI ai = src.GetTrackInfoObject("AI") as AI;
                if (p != null)
                {
                    float was = p.blackbox_desired_laps_per_fuel;
                    Mul(ref p.blackbox_recorded_laps_per_fuel, r);
                    Mul(ref p.blackbox_desired_laps_per_fuel, k);
                    Mul(ref p.blackbox_recorded_laps_per_set_of_tires, r);
                    Mul(ref p.blackbox_desired_laps_per_set_of_tires, k);
                    Mul(ref p.spotter_time_to_beat, t);
                    Log(id + ": laps per tank " + was.ToString("0.#", CultureInfo.InvariantCulture) + " -> "
                        + p.blackbox_desired_laps_per_fuel.ToString("0.#", CultureInfo.InvariantCulture) + ", recorded " + p.blackbox_recorded_laps_per_fuel.ToString("0.##", CultureInfo.InvariantCulture) + ", rating lap times x"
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
