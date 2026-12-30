from src.explore_openstack import read_labels, scan, vm_ids

VM_A = "aaaaaaaa-1111-2222-3333-444444444444"
VM_B = "bbbbbbbb-1111-2222-3333-444444444444"
HEAD = "nova.log 2017-05-16 00:00:01.000 2931 INFO nova.compute.manager [req-1 - -] "


def test_vm_ids_finds_each_way_a_vm_is_written():
    assert vm_ids(f"[instance: {VM_A}] VM Started") == {VM_A}
    assert vm_ids(f'"GET /v2/abc/servers/{VM_A} HTTP/1.1"') == {VM_A}
    assert vm_ids(f"Creating event x for instance {VM_A}") == {VM_A}


def test_vm_ids_ignores_other_ids():
    assert vm_ids(f"[req-{VM_A} - -] image {VM_B} at (/path): checking") == set()


def test_read_labels(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text(f"Anomalies:\n{VM_A} (some reason)\n")
    assert read_labels(path) == {VM_A}


def test_scan_counts_lines_and_vms(tmp_path):
    path = tmp_path / "small.log"
    path.write_text(f"{HEAD}[instance: {VM_A}] a\n{HEAD}[instance: {VM_A}] b\n{HEAD}no vm\nbroken\n")
    files, vms = scan([path])
    assert files.loc[0, ["lines", "lines_with_vm", "vms", "unparsed"]].tolist() == [4, 2, 1, 1]
    assert vms.lines.tolist() == [2]
