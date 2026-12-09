<?php
/**
 * XAMPP REST Endpoint (api_log.php) — v6 6-Class Kit, Cover-State & Front-Plate Logger
 */
header("Content-Type: application/json");
require_once __DIR__ . "/db_config.php";

list($db, $err) = get_db_connection();
if ($err !== null) {
    echo json_encode([
        "mysql_ok" => false,
        "error" => $err,
        "logs" => [],
        "counts" => ["fd" => 0, "plate" => 0, "ak_cov" => 0, "ak_bare" => 0, "only_cov" => 0, "mn" => 0]
    ]);
    exit;
}

if ($_SERVER["REQUEST_METHOD"] === "POST") {
    $raw = file_get_contents("php://input");
    $payload = json_decode($raw, true);
    $source = isset($payload["source"]) ? $payload["source"] : "live_webcam";
    $dets = isset($payload["detections"]) ? $payload["detections"] : [];

    $stmt = $db->prepare("INSERT INTO detection_logs (source_mode, object_name, class_id, confidence, bbox_xyxy) VALUES (?, ?, ?, ?, ?)");
    $inserted = 0;
    foreach ($dets as $d) {
        $obj = $d["class_name"];
        $cid = intval($d["class_id"]);
        $conf = floatval($d["confidence"]);
        $bbox = json_encode($d["bbox"]);
        $stmt->bind_param("ssids", $source, $obj, $cid, $conf, $bbox);
        if ($stmt->execute()) {
            $inserted++;
        }
    }
    $stmt->close();
    echo json_encode(["mysql_ok" => true, "inserted" => $inserted]);
    exit;
}

$counts = ["fd" => 0, "plate" => 0, "ak_cov" => 0, "ak_bare" => 0, "only_cov" => 0, "mn" => 0];
$res_c = $db->query("SELECT object_name, class_id, COUNT(*) AS cnt FROM detection_logs GROUP BY object_name, class_id");
if ($res_c) {
    while ($row = $res_c->fetch_assoc()) {
        $cid = intval($row["class_id"]);
        $nm = $row["object_name"];
        $cnt = intval($row["cnt"]);
        if ($cid === 5 || $nm === "Front Plate") {
            $counts["plate"] += $cnt;
        } elseif ($cid === 0 || strpos($nm, "Flow Detector") !== false) {
            $counts["fd"] += $cnt;
        } elseif ($nm === "Allen Key (With Cover)") {
            $counts["ak_cov"] += $cnt;
        } elseif ($nm === "Allen Key (Without Cover)" || $nm === "Allen Key") {
            $counts["ak_bare"] += $cnt;
        } elseif ($nm === "Only Cover") {
            $counts["only_cov"] += $cnt;
        } elseif ($nm === "WIKA Manual" || $cid === 4) {
            $counts["mn"] += $cnt;
        }
    }
}

$logs = [];
$res_l = $db->query("SELECT id, detected_at, source_mode, object_name, class_id, confidence, bbox_xyxy FROM detection_logs ORDER BY id DESC LIMIT 25");
if ($res_l) {
    while ($row = $res_l->fetch_assoc()) {
        $logs[] = $row;
    }
}

echo json_encode(["mysql_ok" => true, "counts" => $counts, "logs" => $logs]);
?>
