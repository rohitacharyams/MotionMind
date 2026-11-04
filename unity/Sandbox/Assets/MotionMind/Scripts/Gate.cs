using System.Collections;
using UnityEngine;

public class Gate : MonoBehaviour
{
    public float lift = 3.2f; Vector3 closed; float until;
    public System.Action<float> Countdown;
    void Start() => closed = transform.position;
    public void OpenFor(float s) => until = Time.time + s;
    void Update()
    {
        bool open = Time.time < until;
        Vector3 to = closed + (open ? Vector3.up * lift : Vector3.zero);
        transform.position = Vector3.MoveTowards(transform.position, to, (open ? 4f : 1.6f) * Time.deltaTime);
        Countdown?.Invoke(open ? until - Time.time : 0);
    }
}

