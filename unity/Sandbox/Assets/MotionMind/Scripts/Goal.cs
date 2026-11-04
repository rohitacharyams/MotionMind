using System.Collections;
using UnityEngine;

public class Goal : Hazard
{
    public System.Action Reached;
    void OnTriggerEnter(Collider c) { if (Hero(c)) Reached?.Invoke(); }
}

