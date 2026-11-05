using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

/// Per-player memory so a player never gets the same thing twice until everything has been seen.
/// Stored on the device (PlayerPrefs). Other players can still get what this player got - only repeats for
/// the SAME player are avoided. When a pool is exhausted, the least-recently-seen items come back first.
public static class History
{
    const string Key = "history.v1";
    [Serializable] class Data { public List<string> keys = new(); public List<int> when = new(); public int clock; }
    static Data d;
    static Data D
    {
        get
        {
            if (d != null) return d;
            try { d = JsonUtility.FromJson<Data>(PlayerPrefs.GetString(Key, "")) ?? new Data(); }
            catch (Exception) { d = new Data(); }
            return d;
        }
    }

    /// when (game counter) this key was last seen; -1 = never
    public static int LastSeen(string key) { int i = D.keys.IndexOf(key); return i < 0 ? -1 : D.when[i]; }

    public static void Mark(string key)
    {
        int i = D.keys.IndexOf(key);
        if (i < 0) { D.keys.Add(key); D.when.Add(D.clock); } else D.when[i] = D.clock;
    }

    /// call once per game start so "least recently seen" has an order
    public static void Tick() { D.clock++; Save(); }
    public static void Save() => PlayerPrefs.SetString(Key, JsonUtility.ToJson(D));

    /// pick n items: never-seen first (random order), then oldest-seen first
    public static List<T> PickFresh<T>(IEnumerable<T> items, Func<T, string> key, int n, System.Random rng)
        => items.OrderBy(x => LastSeen(key(x))).ThenBy(_ => rng.Next()).Take(n).ToList();

    public static int SeenCount(string prefix) => D.keys.Count(k => k.StartsWith(prefix));
}
