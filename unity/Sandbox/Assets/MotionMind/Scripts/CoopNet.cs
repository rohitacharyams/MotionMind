using Unity.Netcode;
using Unity.Netcode.Transports.UTP;
using UnityEngine;

/// Starts/joins a local-network co-op game (same Wi-Fi). Lives on the NetworkManager object.
/// Prefabs are registered at runtime so nothing depends on hand-edited editor lists.
[RequireComponent(typeof(NetworkManager), typeof(UnityTransport))]
public class CoopNet : MonoBehaviour
{
    public const ushort Port = 7777;
    public const int MaxPlayers = 4;
    public WorldGame game;
    public GameObject playerPrefab, sessionPrefab;
    NetworkManager nm;

    void Awake()
    {
        nm = GetComponent<NetworkManager>();
        nm.NetworkConfig.NetworkTransport = GetComponent<UnityTransport>();
        nm.NetworkConfig.PlayerPrefab = playerPrefab;
        nm.NetworkConfig.ConnectionApproval = true;
        TryAdd(playerPrefab); TryAdd(sessionPrefab);
        nm.ConnectionApprovalCallback = (req, resp) =>
        {
            resp.Approved = nm.ConnectedClientsIds.Count < MaxPlayers;
            resp.CreatePlayerObject = resp.Approved;
            resp.Reason = resp.Approved ? "" : "Game is full (4 players).";
        };
    }
    void TryAdd(GameObject p) { try { nm.AddNetworkPrefab(p); } catch (System.Exception e) { Debug.Log("[Coop] prefab: " + e.Message); } }

    public void Host()
    {
        if (nm.IsListening) return;
        GetComponent<UnityTransport>().SetConnectionData("0.0.0.0", Port, "0.0.0.0");
        if (!nm.StartHost()) { game.NetStatus("Could not start hosting (is port 7777 free?)."); return; }
        Instantiate(sessionPrefab).GetComponent<NetworkObject>().Spawn();
        Status();
        nm.OnClientConnectedCallback += _ => Status();
        nm.OnClientDisconnectCallback += _ => Status();
        game.ShowStartButton(() => CoopSession.Instance?.StartForAll());
    }
    void Status() => game.NetStatus($"Hosting on {LocalIp()}  -  players {nm.ConnectedClientsIds.Count}/{MaxPlayers}\nFriends: tap JOIN with this IP. Then tap START.");

    public void Join(string ip)
    {
        if (nm.IsListening) return;
        ip = (ip ?? "").Trim();
        if (!System.Net.IPAddress.TryParse(ip, out _)) { game.NetStatus("Type the host's IP address first."); return; }
        PlayerPrefs.SetString("joinIp", ip);
        GetComponent<UnityTransport>().SetConnectionData(ip, Port);
        nm.OnClientDisconnectCallback += id =>
        {
            if (id == nm.LocalClientId || !nm.IsConnectedClient) game.NetStatus("Disconnected" + (string.IsNullOrEmpty(nm.DisconnectReason) ? "." : ": " + nm.DisconnectReason));
        };
        nm.OnClientConnectedCallback += id => { if (id == nm.LocalClientId) game.NetStatus("Connected! Waiting for the host to tap START..."); };
        game.NetStatus(nm.StartClient() ? $"Connecting to {ip}..." : "Could not connect.");
    }

    static string LocalIp()
    {
        try
        {
            foreach (var a in System.Net.Dns.GetHostEntry(System.Net.Dns.GetHostName()).AddressList)
                if (a.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork && !System.Net.IPAddress.IsLoopback(a)) return a.ToString();
        }
        catch (System.Exception) { }
        return "this device's IP";
    }
}
