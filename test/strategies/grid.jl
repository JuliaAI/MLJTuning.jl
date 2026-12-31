module TestGrid

using Test
using MLJBase
using StatisticalMeasures
using MLJTuning
# include("../test/models.jl")
# using .Models
using ..Models
using StableRNGs

rng=StableRNGs.StableRNG(1234)

x1 = rand(rng, 100);
x2 = rand(rng, 100);
x3 = rand(rng, 100)
X = (x1=x1, x2=x2, x3=x3);
y = 2*x1 .+ 5*x2 .- 3*x3 .+ 0.2*rand(rng, 100);

mutable struct DummyModel <: Deterministic
    lambda::Float64
    metric::Float64
    kernel::Char
end

dummy_model = DummyModel(4, 9.5, 'k')

mutable struct SuperModel <: Deterministic
    K::Int64
    model1::DummyModel
    model2::DummyModel
end

dummy_model = DummyModel(1.2, 9.5, 'k')
super_model = SuperModel(4, dummy_model, deepcopy(dummy_model))

s = range(super_model, :(model1.kernel), values=['c', 'd'])
r1 = range(super_model, :(model1.lambda), lower=20, upper=31)
rr1 = range(super_model, :(model1.lambda), values=[0.0, 1.0])
r2 = range(super_model, :K, lower=1, upper=11, scale=:log10)

@testset "scale merge" begin
    @test MLJTuning._merge(sin, cos) == sin
    @test MLJTuning._merge(:none, sin) == sin
    @test MLJTuning._merge(sin, :none) == sin
    @test MLJTuning._merge(:log, :linear) == :log
end

@testset "extracting fields and iterators" begin
    ranges = (r1, r2, rr1)
    resolutions = (2, 3, nothing)
    fields, iterators, scales =
        MLJTuning.fields_iterators_and_scales(ranges, resolutions)
    @test fields == [:(model1.lambda), :K]
    @test iterators == [[20.0, 31.0, 0.0, 1.0], [1, 3, 11]]
    @test scales == [:linear, :log10]
end

@testset "setup, default_n" begin
    user_range = [r1, (r2, 3), s]

    # with method:
    tuning = Grid(resolution=2, shuffle=false)
    @test MLJTuning.default_n(tuning, user_range) == 12
    models1 =
        params.((MLJTuning.setup(tuning, super_model, user_range, 4, 3)).models)
    tuning = Grid(resolution=2, rng=123)
    @test MLJTuning.default_n(tuning, user_range) == 12
    models1r =
        params.((MLJTuning.setup(tuning, super_model, user_range, 4, 3)).models)

    # by hand:
    m1 = [(K = 1, model1 = (lambda = 20.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 31.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 3, model1 = (lambda = 20.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 3, model1 = (lambda = 31.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 20.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 31.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 20.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 31.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 3, model1 = (lambda = 20.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 3, model1 = (lambda = 31.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 20.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 31.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))]

    @test m1 == models1
    @test m1 != models1r
    @test Set(m1) == Set(models1r)

    # with method:
    tuning = Grid(goal=9, shuffle=false)
    @test MLJTuning.default_n(tuning, user_range) == 8
    models2 =
        params.((MLJTuning.setup(tuning, super_model, user_range, 4, 3)).models)

    # by hand:
    m2 = [(K = 1, model1 = (lambda = 20.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 31.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 20.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 31.0, metric = 9.5, kernel = 'c'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 20.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 1, model1 = (lambda = 31.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 20.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))
          (K = 11, model1 = (lambda = 31.0, metric = 9.5, kernel = 'd'),
           model2 = (lambda = 1.2, metric = 9.5, kernel = 'k'))]

    @test models2 == m2

end

@testset "goal setting" begin
    # https://github.com/JuliaAI/MLJTuning.jl/issues/239

    r1 = range(Int, :max_depth, lower=1, upper=20)
    r2 = range(Int, :min_samples_split, lower=2, upper=50)
    r3 = range(Int, :min_samples_leaf, lower=1, upper=50)

    for (goal, ranges, correct_n) in [
        (7, [r1, r2], 4),
        (50, [r1, r2, r3], 27),
        (100, [r1, r2, r3], 64),
        (64, [r1, r2, r3], 64),
        ]
        @test MLJTuning.default_n(Grid(goal=goal), ranges) == correct_n
    end

    # goal smaller than the product of the nominal range lengths:
    rf = range(Int, :n_subfeatures, values=[2, 3])
    rp = range(Bool, :post_prune, values=[true, false])
    @test_throws MLJTuning.ERR_TOO_LOW(4, 1) MLJTuning.default_n(Grid(goal=3), [r1, rf, rp])

    # goal leads to resolution of 1:
    rf7 = range(Int, :n_subfeatures, values=[1, 2, 3])
    @test_throws(
        MLJTuning.ERR_TOO_LOW2(3, 2),
        MLJTuning.default_n(Grid(goal=10), [r1, r2, rf7]),
    )

    # with no numeric ranges to play with:
    @test MLJTuning.default_n(Grid(goal=5), [rf, rp]) == 4
    @test_throws MLJTuning.ERR_TOO_LOW(4, 0) MLJTuning.default_n(Grid(goal=3), [rf, rp])
end

@testset "2-parameter tune, with nesting" begin

    sel = FeatureSelector()
    stand = UnivariateStandardizer()
    ridge = FooBarRegressor()
    composite = SimpleDeterministicCompositeModel(transformer=sel, model=ridge)

    features_ = range(composite, :(transformer.features),
                      values=[[:x1], [:x1, :x2], [:x2, :x3], [:x1, :x2, :x3]])
    lambda_ = range(composite, :(model.lambda),
                    lower=1e-6, upper=1e-1, scale=:log10)

    r = [features_, lambda_]

    holdout = Holdout(fraction_train=0.8)
    grid = Grid(resolution=10, rng=123)

    tuned_model = TunedModel(model=composite, tuning=grid,
                             resampling=holdout, measure=rms,
                             range=r)

    tuned = machine(tuned_model, X, y)

    fit!(tuned, verbosity=0)
    rep = MLJBase.report(tuned)
    @test :best_report in keys(rep)
    fp = fitted_params(tuned)
    @test :model in collect(keys(fp.best_fitted_params))
    b = fp.best_model
    @test b isa SimpleDeterministicCompositeModel

    measurements = map(MLJBase.report(tuned).history) do entry
        entry.measurement[1]
    end
    # should be all different:
    @test length(unique(measurements)) == length(measurements)

    @test length(b.transformer.features) == 3

    # get the training error of the tuned_model:
    e = rms(y, predict(tuned, X))

    # check this error has same order of magnitude as best measurement
    # during tuning:
    e_training = MLJBase.report(tuned).best_history_entry.measurement[1]
    ratio = e/e_training
    @test ratio < 10 && ratio > 0.1

    # test weights:
    tuned_model.weights = rand(length(y))
    fit!(tuned, verbosity=0)
    @test e_training != report(tuned).best_history_entry.measurement[1]

    # test plotting part of report:
    @test rep.plotting.parameter_names ==
        ["transformer.features", "model.lambda"]
    @test rep.plotting.parameter_scales == [:none, :log10]
    @test rep.plotting.measurements == measurements
    @test size(rep.plotting.parameter_values) == (40, 2)

end

@testset "basic tuning with training weights" begin

    rng = StableRNGs.StableRNG(1234)
    N = 100
    X = (x = rand(rng, 3N), );
    y = categorical(rand(rng, "abc", 3N));
    model = KNNClassifier()
    r = range(model, :K, lower=2, upper=N)
    tuned_model = TunedModel(model=model,
                             tuning=Grid(),
                             measure=misclassification_rate,
                             resampling=Holdout(fraction_train=2/3),
                             operation=predict_mode,
                             range=r)
    # no weights:
    tuned = machine(tuned_model, X, y)
    fit!(tuned, verbosity=0)
    best1 = fitted_params(tuned).best_model
    posterior1 = mean([predict(tuned, X)...])

    # uniform weights:
    tuned = machine(tuned_model, X, y, fill(1, 3N))
    fit!(tuned, verbosity=0)
    best2 = fitted_params(tuned).best_model
    posterior2 = mean([predict(tuned, X)...])

    @test best1 == best2
    @test all([pdf(posterior1, c) ≈ pdf(posterior2, c) for c in levels(y)])

    # skewed weights:
    w = map(y) do η
        if η == 'a'
            return 2
        elseif η == 'b'
            return 4
        else
            return 1
        end
    end
    tuned = machine(tuned_model, X, y, w)
    fit!(tuned, verbosity=0)
    best3 = fitted_params(tuned).best_model
    posterior3 = mean([predict(tuned, X)...])

    # different tuning outcome:
    # TODO: Investigate: on julia 1.0 this passes but if fails on others:
    # @test best1.K != best3.K

    # "posterior" is skewed appropriately in weighted case:
    @test abs(pdf(posterior3, 'b')/(2*pdf(posterior3, 'a'))  - 1) < 0.15
    @test abs(pdf(posterior3, 'b')/(4*pdf(posterior3, 'c'))  - 1) < 0.15

end

@testset "field duplicated" begin
    N = 100
    X = (x = rand(3N), );
    y = categorical(rand("abc", 3N));

    model = KNNClassifier()
    r1 = range(model, :K, values=[2, 3, 4, 5])
    r2 = range(model, :K, lower=10, upper=50, scale=:log)
    r3 = range(model, :leafsize, values=[10, 11])
    tuning = Grid(resolution=2, shuffle=false)
    tuned_model = TunedModel(model=model,
                             tuning=tuning, measure=BrierScore(),
                             resampling=Holdout(fraction_train=2/3),
                             range=[r1, r2, r3])
    mach = fit!(machine(tuned_model, X, y))
    Kvalues = map(m->m.K, first.(report(mach).history))
    once = [2, 3, 4, 5, 10, 50]
    @test Kvalues == vcat(once, once)
end

@testset "over/under supply of models" begin
    model=KNNRegressor()
    r = range(model, :K, lower=1, upper=20)
    tuned_model = TunedModel(model=model,
                             tuning=Grid(goal=20, shuffle=false),
                             range=r,
                             measure=mae,
                             n=10)
    mach = machine(tuned_model, X, y)
    Ks(mach) = map(entry->entry.model.K, report(mach).history)

    fit!(mach, verbosity=0)
    @test Ks(mach) == 1:10

    tuned_model.n += 3
    @test_logs((:info, r"^Updating"),
               (:info, r"^Attempting to add 3.*to 13"),
               fit!(mach))
    @test Ks(mach) == 1:13

    tuned_model.n = 22
    @test_logs((:info, r"^Updating"),
               (:info, r"^Attempting to add 9.*to 22"),
               (:info, r"^Only 20"),
               fit!(mach))
    @test Ks(mach) == 1:20
end


end # module
true
