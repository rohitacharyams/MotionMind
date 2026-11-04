using System.Collections;
using UnityEngine;

public abstract class Hazard : MonoBehaviour
{
    protected static ParkourController Hero(Collider c) => c.GetComponentInParent<ParkourController>();
}

