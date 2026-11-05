using Unity.Netcode.Components;

/// Owner-authoritative transform sync (each player moves their own avatar).
public class OwnerNetworkTransform : NetworkTransform { protected override bool OnIsServerAuthoritative() => false; }
