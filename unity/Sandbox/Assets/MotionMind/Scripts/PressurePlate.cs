using System.Collections;
using UnityEngine;

public class PressurePlate : Hazard
{
    public Gate gate; public float openFor = 6f;
    void OnTriggerEnter(Collider c) { if (Hero(c)) gate.OpenFor(openFor); }
}

