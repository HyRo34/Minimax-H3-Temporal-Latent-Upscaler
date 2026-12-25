import { app } from "../../scripts/app.js";

const OBSOLETE_FAST_PATCH_INPUTS = new Set([
    "bypass_lora",
    "bypass_lora_strength",
    "pass2_refiner_lora",
    "pass2_refiner_strength",
    "pass2_max_sigma",
]);

const VALID_BLOCK_CACHE = new Set(["off", "safe", "balanced", "fast"]);

function migrateFastPatchNodeData(nodeData) {
    if (!nodeData || nodeData.type !== "MiniMaxH3FastPatch") {
        return false;
    }
    const wv = nodeData.widgets_values;
    if (!Array.isArray(wv) || wv.length < 13) {
        return false;
    }
    if (!VALID_BLOCK_CACHE.has(wv[9]) || typeof wv[10] !== "boolean") {
        return false;
    }

    const legacyMain = wv[4];
    const legacyP2 = wv[6];
    if ((legacyMain && legacyMain !== "none") || (legacyP2 && legacyP2 !== "none")) {
        console.warn(
            "[MiniMaxH3FastPatch] Legacy LoRA fields were removed from MiniMaxH3FastPatch; please move '%s' / '%s' to MiniMax H3 Multi-Bypass LoRA Stack.",
            legacyMain ?? "none",
            legacyP2 ?? "none",
        );
    }

    nodeData.widgets_values = [
        wv[0],
        wv[1],
        wv[2],
        wv[3],
        wv[9],
        wv[10],
        wv[11],
        wv[12],
        wv.length > 13 ? wv[13] : 0.15,
    ];

    if (Array.isArray(nodeData.inputs)) {
        nodeData.inputs = nodeData.inputs.filter(
            (inp) => !inp || !OBSOLETE_FAST_PATCH_INPUTS.has(inp.name) || inp.link != null,
        );
    }
    return true;
}

function migrateGraphData(graphData) {
    if (!graphData || typeof graphData !== "object") {
        return;
    }
    if (Array.isArray(graphData.nodes)) {
        for (const node of graphData.nodes) {
            migrateFastPatchNodeData(node);
        }
    }
    const subgraphs = graphData.definitions?.subgraphs;
    if (Array.isArray(subgraphs)) {
        for (const sub of subgraphs) {
            migrateGraphData(sub);
        }
    }
}

app.registerExtension({
    name: "MiniMaxH3.TemporalUpscaler.Migrations",
    beforeConfigureGraph(graphData) {
        migrateGraphData(graphData);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3FastPatch") {
            return;
        }
        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            migrateFastPatchNodeData(info);
            if (origOnConfigure) {
                return origOnConfigure.apply(this, arguments);
            }
        };
    },
});
