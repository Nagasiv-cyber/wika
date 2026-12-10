<?php
/**
 * XAMPP REST Endpoint (api_log.php) — v7 QC Set-Approval, Screenshot Archive & 6-Class Logger
 */
header("Content-Type: application/json");
require_once __DIR__ . "/db_config.php";

$APPROVED_DIR = __DIR__ . "/approved_sets";
if (!is_dir($APPROVED_DIR)) {
    @mkdir($APPROVED_DIR, 0777, true);
}

list($db, $err) = get_db_connection();
if ($err !== null) {
    echo json_encode([
        "mysql_ok" => false,
        "error" => $err,
        "logs" => [],
        "approved_sets" => [],
        "approved_count" => 0,
        "counts" => ["fd" => 0, "plate" => 0, "ak_cov" => 0, "ak_bare" => 0, "only_cov" => 0, "mn" => 0]
    ]);
    exit;
}

if ($_SERVER["REQUEST_METHOD"] === "POST") {
    $raw = file_get_contents("php://input");
    $payload = json_decode($raw, true);
    $action = isset($payload["action"]) ? $payload["action"] : "log_detections";

    if ($action === "reset_approved_sets" || $action === "reset_all") {
        @$db->query("TRUNCATE TABLE approved_sets");
        @$db->query("TRUNCATE TABLE detection_logs");
        $db->query("DELETE FROM approved_sets");
        $db->query("DELETE FROM detection_logs");
        foreach (glob($APPROVED_DIR . "/*.jpg") as $f) {
            @unlink($f);
        }
        echo json_encode([
            "mysql_ok" => true,
            "reset" => true,
            "approved_count" => 0,
            "counts" => ["fd" => 0, "plate" => 0, "ak_cov" => 0, "ak_bare" => 0, "only_cov" => 0, "mn" => 0]
        ]);
        exit;
    }

    if ($action === "log_approved_set") {
        $set_code = isset($payload["set_code"]) ? $payload["set_code"] : "SET-001";
        $source = isset($payload["source"]) ? $payload["source"] : "live_webcam";
        $fname = isset($payload["screenshot_file"]) ? basename($payload["screenshot_file"]) : ("SET_" . time() . ".jpg");
        $items_str = isset($payload["items_verified"]) ? $payload["items_verified"] : "Flow Detector (With Plate) + Allen Key (With Cover) + WIKA Manual";
        $b64 = isset($payload["screenshot_b64"]) ? $payload["screenshot_b64"] : "";

        if ($b64 !== "") {
            @file_put_contents($APPROVED_DIR . "/" . $fname, base64_decode($b64));
        }

        $stmt = $db->prepare("INSERT INTO approved_sets (set_code, source_mode, screenshot_file, items_verified) VALUES (?, ?, ?, ?)");
        $stmt->bind_param("ssss", $set_code, $source, $fname, $items_str);
        $stmt->execute();
        $stmt->close();
        echo json_encode(["mysql_ok" => true, "saved_set" => $set_code, "screenshot_file" => $fname]);
        exit;
    }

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

$approved_count = 0;
$res_ac = $db->query("SELECT COUNT(*) AS cnt FROM approved_sets");
if ($res_ac && ($arow = $res_ac->fetch_assoc())) {
    $approved_count = intval($arow["cnt"]);
}

$approved_sets = [];
$res_as = $db->query("SELECT id, set_code, approved_at, source_mode, screenshot_file, items_verified FROM approved_sets ORDER BY id DESC LIMIT 12");
if ($res_as) {
    while ($row = $res_as->fetch_assoc()) {
        $approved_sets[] = $row;
    }
}

$logs = [];
$res_l = $db->query("SELECT id, detected_at, source_mode, object_name, class_id, confidence, bbox_xyxy FROM detection_logs ORDER BY id DESC LIMIT 20");
if ($res_l) {
    while ($row = $res_l->fetch_assoc()) {
        $logs[] = $row;
    }
}

echo json_encode([
    "mysql_ok" => true,
    "approved_count" => $approved_count,
    "approved_sets" => $approved_sets,
    "counts" => $counts,
    "logs" => $logs
]);
?>
