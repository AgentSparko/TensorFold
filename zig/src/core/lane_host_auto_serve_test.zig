//! Host tests for LaneHost opt-in auto_serve_tuner + core/autotune (#10584) governor integration.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const host = @import("lane_host.zig");
const tuner = @import("auto_serve_tuner/root.zig");
const autotune = @import("autotune/root.zig");
const gov_bridge = @import("lane_host_governor.zig");
const t = std.testing;

test {
    _ = @import("lane_edit_copy_test.zig");
}

const gib: u64 = 1024 * 1024 * 1024;

fn testProfile() tuner.HardwareProfile {
    return .{
        .backend = .cuda,
        .free_memory_bytes = 64 * gib,
        .bandwidth_gbps = 1000,
        .compute_tflops = 200,
        .model_weight_bytes = 16 * gib,
        .kv_bytes_per_token = 65536,
        .vram_headroom_bytes = 4 * gib,
        .min_context_tokens = 2048,
        .max_model_context = 65536,
        .supports_speculative = true,
        .unified_memory = false,
    };
}

fn withHost(comptime body: fn (*host.LaneHost) anyerror!void) !void {
    const a = t.allocator;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .speculate = true, .drafts = 7 }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var h = host.LaneHost.init(a, t.io, &core, .{ .lanes = 2, .context_window = 16384 });
    try body(&h);
}

const FakeRunner = struct {
    cur: autotune.CandidateConfig = autotune.CandidateConfig.canonical,
    work: autotune.governor.Work = .warmup,
    drift_chunk: ?autotune.knobs.PrefillChunk = null,
    fast_chunk: autotune.knobs.PrefillChunk = .c1024,
    fast_depth: u8 = 6,

    const ref_toks = [_]u32{ 11, 22, 33, 44 };
    const drift_toks = [_]u32{ 11, 22, 99, 44 };
    const ref_logits = [_]f32{ 3.5, -1.25, 0.5, 2.0 };

    fn runner(self: *FakeRunner) autotune.TrialRunner {
        return .{ .ptr = self, .vtable = &.{ .should_yield = shouldYield, .start = start, .poll = poll, .cancel = cancel } };
    }
    fn shouldYield(_: *anyopaque) bool {
        return false;
    }
    fn start(ptr: *anyopaque, cfg: autotune.CandidateConfig, work: autotune.governor.Work, _: u64) autotune.governor.TrialError!void {
        const self: *FakeRunner = @ptrCast(@alignCast(ptr));
        self.cur = cfg;
        self.work = work;
    }
    fn poll(ptr: *anyopaque, _: u64) autotune.governor.TrialError!autotune.governor.Step {
        const self: *FakeRunner = @ptrCast(@alignCast(ptr));
        if (self.work == .warmup) return .warmed;
        const is_drift = if (self.drift_chunk) |dc| self.cur.prefill_chunk == dc else false;
        const fast = (self.cur.prefill_chunk == self.fast_chunk) or (self.cur.draft_depth.value == self.fast_depth);
        return .{ .measured = .{
            .latency_ns = if (fast) 700_000 else 1_000_000,
            .tokens = if (is_drift) &drift_toks else &ref_toks,
            .logits = autotune.verify_gate.Logits.fromFloats(&ref_logits),
        } };
    }
    fn cancel(_: *anyopaque) void {}
};

test "auto_serve_tuner wiring: off by default makes zero observations and leaves prefill tokens untouched" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            const before = h.share.tokens;
            try t.expectEqual(api.AutoServeMode.off, h.auto_serve.mode);
            const dec = try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 2000, .p95_ttft_ms = 200, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3100 });
            try t.expect(dec == null);
            try t.expectEqual(@as(u64, 0), h.auto_serve.observations);
            try t.expectEqual(before, h.share.tokens);
        }
    }.run);
}

test "auto_serve_tuner wiring: shadow mode records controller probes without mutating live serving knobs" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 512;
            try h.auto_serve.enable(.shadow, testProfile(), .{}, h.share.tokens);
            const dec = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 })).?;
            try t.expectEqual(tuner.ActionKind.probe_started, dec.action);
            try t.expectEqual(@as(u64, 1), h.auto_serve.observations);
            try t.expectEqual(@as(u64, 0), h.auto_serve.applied_changes);
            try t.expectEqual(@as(u32, 512), h.share.tokens);
        }
    }.run);
}

test "auto_serve_tuner wiring: canary mode probes prefill_chunk and rolls back on emergency VRAM pressure" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 512;
            try h.auto_serve.enable(.canary, testProfile(), .{}, h.share.tokens);
            const probe = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 })).?;
            try t.expectEqual(tuner.ActionKind.probe_started, probe.action);
            try t.expectEqual(tuner.KnobKind.prefill_chunk, probe.probed_knob.?);
            try t.expectEqual(probe.active_knobs.prefill_chunk_tokens, h.share.tokens);
            try t.expectEqual(@as(u64, 1), h.auto_serve.applied_changes);

            // Sudden VRAM emergency must trigger automatic rollback back to or below baseline.
            const backoff = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 60, .prefill_tok_per_s = 800, .p95_ttft_ms = 900, .p95_tpot_ms = 40, .vram_used_bytes = 61 * gib, .vram_pressure_bps = 9500, .active_streams = 2 })).?;
            try t.expectEqual(tuner.ActionKind.emergency_backoff, backoff.action);
            try t.expect(h.share.tokens <= 512);
            try t.expect(h.auto_serve.rollbacks_applied >= 1);
        }
    }.run);
}

test "core/autotune governor wiring: shadow observes exact winner without mutating live knobs" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            h.core.rule.most_drafts = 4;
            try h.auto_serve.gov.enable(.shadow, 2048, 4, 7);
            var fake = FakeRunner{ .fast_chunk = .c1024, .drift_chunk = .c512 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c512, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
            };
            const out = (try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 })).?;
            try t.expect(out == .completed);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.exactness_blacklists);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.governor_promotions);

            const step = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 120 });
            try t.expectEqual(gov_bridge.StepAction.shadow_logged, step.action);
            try t.expectEqual(@as(u32, 1024), step.proposed_value);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);
        }
    }.run);
}

test "core/autotune governor wiring: single-knob canary commits wins and auto-rolls back on regression" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            h.core.rule.most_drafts = 4;
            try h.auto_serve.gov.enable(.canary, 2048, 4, 7);

            // 1. Promote prefill_chunk=1024 and draft_depth=6 together; canary must apply ONE knob first!
            var fake = FakeRunner{ .fast_chunk = .c1024, .fast_depth = 6 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 6 }, .dispatch = .default, .concurrency = 1 },
            };
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });

            const s1 = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 100 });
            try t.expectEqual(gov_bridge.StepAction.canary_started, s1.action);
            try t.expectEqual(gov_bridge.KnobChoice.prefill_chunk, s1.knob.?);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);

            // Two clean windows commit prefill_chunk=1024 as the new verified baseline.
            const s2 = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 85 });
            try t.expectEqual(gov_bridge.StepAction.canary_observing, s2.action);
            const s3 = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 82 });
            try t.expectEqual(gov_bridge.StepAction.canary_committed, s3.action);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_commits);

            // 2. Next canary tries the second knob (draft_depth=6) alone, then regresses on latency + exactness!
            const d1 = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 82 });
            try t.expectEqual(gov_bridge.StepAction.canary_started, d1.action);
            try t.expectEqual(gov_bridge.KnobChoice.draft_depth, d1.knob.?);
            try t.expectEqual(@as(u32, 6), h.core.rule.most_drafts);

            const d_rb = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 210, .error_count = 1, .exact_ok = false });
            try t.expectEqual(gov_bridge.StepAction.canary_rolled_back, d_rb.action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_rollbacks);
            try t.expect(h.auto_serve.gov.exactness_blacklists >= 1);

            // Blacklisted candidate must never re-enter canary.
            const d_after = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 80 });
            try t.expectEqual(gov_bridge.StepAction.inactive, d_after.action);
        }
    }.run);
}

test "core/autotune governor hardening: value-moved State stays safe and owns prefill without dual mutation" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            try h.auto_serve.enable(.canary, testProfile(), .{}, h.share.tokens);
            var fake = FakeRunner{ .fast_chunk = .c1024, .fast_depth = 99 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
            };
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });

            // Move governor State by value and write it back; must remain valid with zero interior pointers.
            const moved = h.auto_serve.gov;
            h.auto_serve.gov = moved;
            try t.expect(h.auto_serve.gov.ownsPrefillKnob(.mixed));

            // observeWithHealth lets governor own h.share.tokens without AutoServeController overwriting it.
            _ = try h.auto_serve.observeWithHealth(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 80, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 }, 0, true);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u64, 0), h.auto_serve.applied_changes);

            // Real exact_ok=false health signal must immediately roll back and blacklist the active canary.
            _ = try h.auto_serve.observeWithHealth(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 80, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 }, 0, false);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_rollbacks);
            try t.expect(h.auto_serve.gov.exactness_blacklists >= 1);
        }
    }.run);
}
