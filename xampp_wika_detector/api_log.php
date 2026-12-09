<?php
/**
 * XAMPP REST Endpoint (api_log.php)
 * - POST: Logs newly detected Flow Detectors / Allen Keys into XAMPP MySQL
 * - GET:  Returns summary counts & latest 20 detections from XAMPP MySQL
 */
header("Content-Type: application/json");
require_once __DIR__ . "/db_config.php";

list($db, $err) = get_db_connection();
if ($err !== null) {
    echo json_encode(["mysql_ok" => false, "error" => $err, "logs" => [], "counts" => ["fd" => 0, "ak" => 0]]);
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

// GET summary & recent logs (3 classes: 0=Flow Detector, 1=Allen Key, 2=WIKA Manual)
$counts = ["fd" => 0, "ak" => 0, "mn" => 0];
$res_c = $db->query("SELECT class_id, COUNT(*) AS cnt FROM detection_logs GROUP BY class_id");
if ($res_c) {
    while ($row = $res_c->fetch_assoc()) {
        $cid = intval($row["class_id"]);
        if ($cid === 0) $counts["fd"] = intval($row["cnt"]);
        if ($cid === 1) $counts["ak"] = intval($row["cnt"]);
        if ($cid === 2) $counts["mn"] = intval($row["cnt"]);
    }
}

$logs = [];
$res_l = $db->query("SELECT id, detected_at, source_mode, object_name, class_id, confidence, bbox_xyxy FROM detection_logs ORDER BY id DESC LIMIT 20");
if ($res_l) {
    while ($row = $res_l->fetch_assoc()) {
        $logs[] = $row;
    }
}

echo json_encode(["mysql_ok" => true, "counts" => $counts, "logs" => $logs]);
?>
