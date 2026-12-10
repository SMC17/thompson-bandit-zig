// bandit-alloc: capacity shares over caller-supplied (successes, failures) counts.
// bandit-task pins a fixture; this is the same allocator on real outcomes.
// usage: bandit-alloc <seed> <floor> <s1> <f1> [<s2> <f2> ...]
// Emits one JSON object: alpha, beta, posterior_means, shares. Same seed + toolchain => same bytes.
const std = @import("std");
const bandit = @import("thompson_bandit");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 5 or (args.len - 3) % 2 != 0) return error.InvalidArguments;
    const seed = try std.fmt.parseInt(u64, args[1], 10);
    const floor = try std.fmt.parseFloat(f64, args[2]);
    const n = (args.len - 3) / 2;
    const gpa = init.gpa;
    var allocator = try bandit.CapacityAllocator.init(gpa, n, floor);
    defer allocator.deinit();
    const alpha = try init.arena.allocator().alloc(u64, n);
    const beta = try init.arena.allocator().alloc(u64, n);
    const means = try init.arena.allocator().alloc(f64, n);
    for (0..n) |i| {
        const s = try std.fmt.parseInt(u64, args[3 + 2 * i], 10);
        const f = try std.fmt.parseInt(u64, args[4 + 2 * i], 10);
        allocator.arm(i).* = .fromCounts(s, f);
        alpha[i] = allocator.arm(i).alpha;
        beta[i] = allocator.arm(i).beta;
        means[i] = allocator.arm(i).mean();
    }
    var rng = bandit.rngFromSeed(seed);
    const shares = try allocator.allocate(&rng);
    defer gpa.free(shares);
    const record = try std.json.Stringify.valueAlloc(gpa, .{
        .schema = 1, .seed = seed, .floor = floor,
        .alpha = alpha, .beta = beta, .posterior_means = means, .shares = shares,
    }, .{});
    defer gpa.free(record);
    try std.Io.File.stdout().writeStreamingAll(init.io, record);
    try std.Io.File.stdout().writeStreamingAll(init.io, "\n");
}
