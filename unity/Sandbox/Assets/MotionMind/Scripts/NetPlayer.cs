using Unity.Netcode;
using Unity.Netcode.Components;
using UnityEngine;

/// A networked player avatar. The owner drives it with the normal controls; everyone else sees it move.
public class NetPlayer : NetworkBehaviour
{
    public override void OnNetworkSpawn()
    {
        var pk = GetComponent<ParkourController>();
        var cc = GetComponent<CharacterController>();
        if (IsOwner)
        {
            FindFirstObjectByType<WorldGame>().Bind(pk);
        }
        else
        {
            pk.enabled = false; cc.enabled = false;       // remote: position/animation come from the network
        }
        name = $"Player {OwnerClientId + 1}{(IsOwner ? " (you)" : "")}";
        var tag = new GameObject("Nameplate").AddComponent<TextMesh>();
        tag.transform.SetParent(transform, false); tag.transform.localPosition = new Vector3(0, 2.05f, 0);
        tag.text = $"P{OwnerClientId + 1}"; tag.characterSize = 0.06f; tag.fontSize = 60; tag.anchor = TextAnchor.MiddleCenter;
        tag.color = IsOwner ? new Color(1f, 0.8f, 0.3f) : new Color(0.5f, 0.85f, 1f);
        tag.gameObject.AddComponent<FaceCamera>();
    }

    public override void OnNetworkDespawn()
    {
        if (IsOwner) { var g = FindFirstObjectByType<WorldGame>(); if (g) g.LostConnection(); }
    }
}
