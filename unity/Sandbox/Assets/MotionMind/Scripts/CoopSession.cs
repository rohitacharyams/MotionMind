using System.Collections.Generic;
using System.Linq;
using Unity.Netcode;
using UnityEngine;

/// Network-spawned by the host after it starts. The host's seed decides the places and clues for everyone;
/// clue pickups are confirmed by the host so two players can't take the same clue; scores are shown to all.
public class CoopSession : NetworkBehaviour
{
    public static CoopSession Instance { get; private set; }
    WorldGame game;
    readonly Dictionary<ulong, (int round, int total)> scores = new();
    readonly HashSet<int> taken = new();

    public override void OnNetworkSpawn()
    {
        Instance = this;
        game = FindFirstObjectByType<WorldGame>();
        game.session = this;
    }
    public override void OnNetworkDespawn() { if (Instance == this) Instance = null; }

    public void StartForAll()
    {
        if (!IsServer) return;
        scores.Clear(); taken.Clear();
        int seed = Random.Range(1, int.MaxValue);
        var ids = NetworkManager.ConnectedClientsIds.ToList();
        for (int i = 0; i < ids.Count; i++)
            StartGameClientRpc(seed, i, new ClientRpcParams { Send = new ClientRpcSendParams { TargetClientIds = new[] { ids[i] } } });
    }

    [ClientRpc] void StartGameClientRpc(int seed, int slot, ClientRpcParams p = default) => game.StartGame(seed, true, slot);

    public void RequestClue(int i) => RequestClueServerRpc(i);

    [ServerRpc(RequireOwnership = false)]
    void RequestClueServerRpc(int i, ServerRpcParams p = default)
    {
        if (!taken.Add(i)) return;
        ClueTakenClientRpc(i, $"Player {p.Receive.SenderClientId + 1}");
    }

    [ClientRpc] void ClueTakenClientRpc(int i, string who) => game.ApplyClue(i, who);

    public void ReportScore(int roundPts, int total) => ReportScoreServerRpc(roundPts, total);

    [ServerRpc(RequireOwnership = false)]
    void ReportScoreServerRpc(int roundPts, int total, ServerRpcParams p = default)
    {
        scores[p.Receive.SenderClientId] = (roundPts, total);
        string board = "SCORES\n" + string.Join("\n", scores.OrderByDescending(kv => kv.Value.total)
            .Select(kv => $"Player {kv.Key + 1}:  +{kv.Value.round:N0}   (total {kv.Value.total:N0})"));
        BoardClientRpc(board);
    }

    [ClientRpc] void BoardClientRpc(string board) => game.ShowBoard(board);

    public void HostNextRound() { if (IsServer) { taken.Clear(); NextRoundClientRpc(); } }

    [ClientRpc] void NextRoundClientRpc() => game.RemoteNextRound();
}
