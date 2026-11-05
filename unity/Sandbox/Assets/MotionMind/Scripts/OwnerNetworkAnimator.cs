using Unity.Netcode.Components;

/// Owner-authoritative animator sync.
public class OwnerNetworkAnimator : NetworkAnimator { protected override bool OnIsServerAuthoritative() => false; }
