/**
 * @file astrocyte_nonlinear_test.cpp
 * @brief Tests for nonlinear astrocyte dynamics and serialization.
 * @author Yuliya Tsybina
 * @date 2026
 * @license Apache 2.0
 * @copyright © 2026 Lobachevsky University
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <knp/backends/cpu-single-threaded/backend.h>
#include <knp/core/astrocyte_tags.h>
#include <knp/framework/sonata/network_io.h>
#include <knp/neuron-traits/all_traits.h>

#include <tests_common.h>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <vector>

#include <highfive/highfive.hpp>

namespace
{
using Model = knp::neuron_traits::AstrocyteNonlinear;
using Parameters = knp::neuron_traits::neuron_parameters<Model>;
using Population = knp::core::Population<Model>;
using Simple = knp::neuron_traits::AstrocyteSimple;
using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;

class TestingBackendST : public knp::backends::single_threaded_cpu::SingleThreadedCPUBackend
{
public:
    void _init() override { knp::backends::single_threaded_cpu::SingleThreadedCPUBackend::_init(); }
};


std::vector<Parameters> run_astrocyte(
    const Parameters &parameters, size_t steps, const std::vector<float> &impacts = {},
    knp::synapse_traits::OutputType output_type = knp::synapse_traits::OutputType::EXCITATORY)
{
    const knp::core::UID population_uid, input_uid;
    Population population{population_uid, [&parameters](size_t) { return parameters; }, 1};
    TestingBackendST backend;
    backend.subscribe<knp::core::messaging::SynapticImpactMessage>(population_uid, {input_uid});
    auto endpoint = backend.get_message_bus().create_endpoint();
    backend.load_populations({population});
    backend._init();
    const auto &state = std::get<Population>(*backend.begin_populations())[0];
    std::vector<Parameters> result;
    result.reserve(steps);
    for (size_t step = 0; step < steps; ++step)
    {
        if (step < impacts.size() && impacts[step] != 0)
        {
            const knp::core::messaging::SynapticImpact impact{0, impacts[step], output_type, 0, 0};
            endpoint.send_message(knp::core::messaging::SynapticImpactMessage{
                {input_uid, step}, knp::core::UID{false}, population_uid, true, {impact}});
        }
        backend._step();
        result.push_back(state);
    }
    return result;
}
}  // namespace


TEST(AstrocyteNonlinear, AmplitudeResponse)
{
    Parameters parameters;
    float previous_amplitude = 0.F;
    for (float impact : {1.F, 5.F, 10.F, 20.F})
    {
        const auto states =
            run_astrocyte(parameters, parameters.window_steps_, {impact / parameters.impact_multiplier_});
        ASSERT_FALSE(states.empty());
        const auto &state = states.back();
        EXPECT_TRUE(state.pulse_active_);
        EXPECT_GT(state.amplitude_, previous_amplitude);
        EXPECT_LE(state.amplitude_, parameters.amplitude_max_);
        EXPECT_GT(state.calcium_, 0.F);
        EXPECT_LE(state.calcium_, state.amplitude_);
        previous_amplitude = state.amplitude_;
    }
    Parameters unscaled = parameters;
    unscaled.impact_multiplier_ = 1.F;
    const float impact = parameters.impact_midpoint_ / parameters.impact_multiplier_;
    const auto amplified = run_astrocyte(parameters, parameters.window_steps_, {impact});
    const auto baseline = run_astrocyte(unscaled, parameters.window_steps_, {impact});
    const auto equivalent = run_astrocyte(unscaled, parameters.window_steps_, {parameters.impact_midpoint_});
    EXPECT_GT(amplified.back().amplitude_, baseline.back().amplitude_);
    EXPECT_FLOAT_EQ(amplified.back().amplitude_, equivalent.back().amplitude_);
    EXPECT_FLOAT_EQ(amplified.back().total_impact_, impact);
}


TEST(AstrocyteNonlinear, WindowPulseAndIgnoredImpacts)
{
    Parameters parameters;
    const size_t width = parameters.window_steps_;
    const size_t pulse_steps = static_cast<size_t>(parameters.pulse_duration_ / parameters.dt_) + 1;
    const size_t restart = width + pulse_steps - 1;
    std::vector<float> impacts(restart + width, 0);
    impacts[0] = 8;
    std::fill(impacts.begin() + width, impacts.begin() + restart, 100.F);
    impacts[restart] = 3;
    const auto states = run_astrocyte(parameters, impacts.size(), impacts);
    EXPECT_FALSE(states[width - 2].pulse_active_);
    EXPECT_TRUE(states[width - 1].pulse_active_);
    EXPECT_EQ(states[width - 1].activation_count_, 1);
    EXPECT_TRUE(states[restart - 1].pulse_active_);
    EXPECT_EQ(states[restart - 1].total_impact_, 8);
    EXPECT_EQ(states[restart - 1].impact_sum_, 0);
    EXPECT_FALSE(states[restart].pulse_active_);
    EXPECT_FLOAT_EQ(states[restart].calcium_, 0.F);
    EXPECT_EQ(states[restart].window_step_, 1);
    EXPECT_EQ(states[restart].impact_sum_, 3);
    EXPECT_TRUE(states.back().pulse_active_);
    EXPECT_EQ(states.back().activation_count_, 2);
    EXPECT_EQ(states.back().total_impact_, 11);
    EXPECT_FLOAT_EQ(states[width - 1].last_impact_sum_, 8.F);
    EXPECT_TRUE(states[width - 1].accumulating_);
    EXPECT_FALSE(states[width].accumulating_);
    EXPECT_FALSE(states[restart - 1].accumulating_);
    EXPECT_TRUE(states[restart].accumulating_);
}


TEST(AstrocyteNonlinear, EmptyWindowsDoNotActivate)
{
    Parameters parameters;
    const auto states = run_astrocyte(parameters, 2 * parameters.window_steps_);
    for (const auto &state : states)
    {
        EXPECT_FALSE(state.pulse_active_);
        EXPECT_FLOAT_EQ(state.calcium_, 0.F);
        EXPECT_EQ(state.activation_count_, 0);
    }
}


TEST(AstrocyteNonlinear, SlidingWindowAndFiveStepChecks)
{
    Parameters parameters;
    const size_t width = parameters.window_steps_;
    const size_t stride = parameters.window_stride_;
    std::vector<float> impacts(width + stride, 0);
    impacts[width] = 8;
    const auto states = run_astrocyte(parameters, impacts.size(), impacts);
    for (size_t step = 0; step < width + stride - 1; ++step) EXPECT_FALSE(states[step].pulse_active_);
    EXPECT_TRUE(states.back().pulse_active_);
    EXPECT_EQ(states.back().activation_count_, 1);
    EXPECT_EQ(states.back().total_impact_, 8);
}


TEST(AstrocyteNonlinear, ImpactCapAndTimeScale)
{
    Parameters parameters;
    const size_t width = parameters.window_steps_;
    const size_t duration = static_cast<size_t>(parameters.pulse_duration_ / parameters.dt_);
    const float input_at_cap = parameters.impact_sum_max_ / parameters.impact_multiplier_;
    const auto limited = run_astrocyte(parameters, width + duration, {input_at_cap});
    const auto excessive = run_astrocyte(parameters, width + duration, {10 * parameters.impact_sum_max_});
    for (size_t step = width - 1; step < limited.size(); ++step)
    {
        EXPECT_FLOAT_EQ(excessive[step].amplitude_, limited[step].amplitude_);
        EXPECT_FLOAT_EQ(excessive[step].calcium_, limited[step].calcium_);
    }
    EXPECT_FLOAT_EQ(limited.back().total_impact_, input_at_cap);
    EXPECT_EQ(excessive.back().total_impact_, 10 * parameters.impact_sum_max_);
    const auto peak = std::max_element(
        limited.begin(), limited.end(),
        [](const auto &left, const auto &right) { return left.calcium_ < right.calcium_; });
    EXPECT_GT(peak->calcium_, limited[width - 1].calcium_);
    EXPECT_GT(peak->calcium_, limited.back().calcium_);
    EXPECT_LE(peak->calcium_, parameters.amplitude_max_);

    Parameters stretched = parameters;
    stretched.pulse_time_scale_ *= 2.F;
    stretched.pulse_duration_ *= 2.F;
    const auto stretched_states = run_astrocyte(stretched, width + 2 * duration, {input_at_cap});
    for (size_t time = 0; time <= duration; ++time)
        EXPECT_FLOAT_EQ(stretched_states[width - 1 + 2 * time].calcium_, limited[width - 1 + time].calcium_);
}


TEST(AstrocyteNonlinear, InvalidParameters)
{
    Parameters parameters;
    parameters.window_steps_ = 0;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.window_steps_ = 50;
    parameters.window_stride_ = 0;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.window_stride_ = 5;
    parameters.pulse_time_scale_ = 0.F;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.pulse_time_scale_ = 100.F;
    parameters.dt_ = 0.F;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.dt_ = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.dt_ = 1.F;
    parameters.pulse_duration_ = -1.F;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters = Parameters{};
    for (float multiplier :
         {0.F, -1.F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        parameters.impact_multiplier_ = multiplier;
        EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    }
}


TEST(AstrocyteNonlinear, ModulationThresholdAndPulseEnd)
{
    Parameters parameters;
    parameters.pulse_active_ = true;
    parameters.amplitude_ = parameters.amplitude_max_;
    parameters.pulse_time_ = 2.F * parameters.pulse_time_scale_;
    parameters.active_weight_multiplier_ = 10.F;
    Population population{[parameters](size_t) { return parameters; }, 1};
    const knp::core::UID neuron_uid;
    auto generator = [](size_t) -> std::optional<DeltaProjection::Synapse> {
        return DeltaProjection::Synapse{{0.2F, 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, 0};
    };
    DeltaProjection controlled{neuron_uid, neuron_uid, generator, 1};
    population.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
        std::vector<knp::core::UID>{controlled.get_uid()};
    DeltaProjection untouched{neuron_uid, neuron_uid, generator, 1};
    TestingBackendST backend;
    backend.load_populations({population});
    backend.load_projections({controlled, untouched});
    backend._init();
    auto &state = std::get<Population>(*backend.begin_populations())[0];
    auto weight = [&backend](size_t index)
    {
        const auto &projection = std::get<DeltaProjection>((backend.begin_projections() + index)->arg_);
        return std::get<knp::core::synapse_data>(projection[0]).weight_;
    };
    backend._step();
    ASSERT_GE(state.calcium_, parameters.modulation_threshold_);
    EXPECT_FLOAT_EQ(weight(0), 2.F);
    EXPECT_FLOAT_EQ(weight(1), 0.2F);
    state.modulation_threshold_ = state.calcium_;
    state.pulse_time_ = parameters.pulse_time_;
    backend._step();
    EXPECT_FLOAT_EQ(state.calcium_, state.modulation_threshold_);
    EXPECT_FLOAT_EQ(weight(0), 2.F);
    state.modulation_threshold_ += 0.01F;
    state.pulse_time_ = parameters.pulse_time_;
    backend._step();
    EXPECT_FLOAT_EQ(weight(0), 0.2F);
    state.pulse_time_ = parameters.pulse_duration_ + parameters.dt_;
    backend._step();
    EXPECT_FALSE(state.pulse_active_);
    EXPECT_FLOAT_EQ(state.calcium_, 0.F);
    EXPECT_FLOAT_EQ(weight(0), 0.2F);
    EXPECT_FLOAT_EQ(weight(1), 0.2F);
}


TEST(AstrocyteNonlinear, SonataMixedModelsAndContinuation)
{
    Parameters parameters;
    parameters.window_steps_ = 4;
    parameters.window_stride_ = 2;
    parameters.window_position_ = 2;
    parameters.window_check_step_ = 1;
    parameters.impact_multiplier_ = 3.F;
    parameters.impact_sum_max_ = 17;
    parameters.pulse_time_scale_ = 50.F;
    parameters.impact_history_ = {3.5F, -0.5F, 0.F, 0.F};
    parameters.dt_ = 0.5F;
    parameters.pulse_duration_ = 6.F;
    parameters.amplitude_max_ = 0.7F;
    parameters.amplitude_slope_ = 0.4F;
    parameters.impact_midpoint_ = 6.F;
    parameters.rise_slope_ = 4.F;
    parameters.fall_slope_ = 1.5F;
    parameters.rise_time_ = 2.F;
    parameters.fall_time_scale_ = 7.F;
    parameters.modulation_threshold_ = 0.03F;
    parameters.active_weight_multiplier_ = 4.F;
    parameters.min_weight_ = 0.002F;
    parameters.calcium_ = 0.01F;
    parameters.window_step_ = 2;
    parameters.impact_sum_ = 3;
    parameters.last_impact_sum_ = 3.5F;
    parameters.accumulating_ = false;
    parameters.total_impact_ = 15;
    parameters.activation_count_ = 3;
    parameters.impact_sum_this_step_ = 2;
    parameters.pulse_active_ = false;
    parameters.pulse_time_ = 0.F;
    parameters.amplitude_ = 0.2F;
    Population nonlinear{[parameters](size_t) { return parameters; }, 1};
    const auto nonlinear_uid = nonlinear.get_uid();
    knp::core::Population<Simple> simple{[](size_t) { return knp::neuron_traits::neuron_parameters<Simple>{}; }, 1};
    const auto simple_uid = simple.get_uid();
    DeltaProjection projection{
        simple_uid, nonlinear_uid,
        [](size_t) -> std::optional<DeltaProjection::Synapse> {
            return DeltaProjection::Synapse{{1.F, 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, 0};
        },
        1};
    const auto controlled_uid = projection.get_uid();
    nonlinear.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
        std::vector<knp::core::UID>{controlled_uid};
    knp::framework::Network network;
    network.add_population(std::move(simple));
    network.add_population(std::move(nonlinear));
    network.add_projection(std::move(projection));
    const auto path = std::filesystem::current_path() / ("nonlinear-roundtrip-" + std::string(knp::core::UID{}));
    std::filesystem::create_directory(path);
    knp::framework::sonata::save_network(network, path);
    {
        HighFive::File file((path / "network/populations.h5").string(), HighFive::File::ReadOnly);
        const auto nodes = file.getGroup("nodes");
        EXPECT_EQ(
            nodes.getGroup(std::string(simple_uid)).getDataSet("node_type_id").read<std::vector<size_t>>()[0], 105);
        EXPECT_EQ(
            nodes.getGroup(std::string(nonlinear_uid)).getDataSet("node_type_id").read<std::vector<size_t>>()[0], 106);
    }
    auto restored = knp::framework::sonata::load_network(path);
    ASSERT_EQ(restored.populations_count(), 2);
    ASSERT_EQ(restored.projections_count(), 1);
    const auto &restored_nonlinear = restored.get_population<Model>(nonlinear_uid);
    ASSERT_TRUE(restored_nonlinear.get_tags().exists(knp::core::tags::astrocyte_modulated_projections_tag));
    EXPECT_EQ(
        restored_nonlinear.get_tags().get_tag<std::vector<knp::core::UID>>(
            knp::core::tags::astrocyte_modulated_projections_tag),
        std::vector<knp::core::UID>{controlled_uid});
    auto actual = restored_nonlinear[0];
    EXPECT_FLOAT_EQ(actual.calcium_, parameters.calcium_);
    EXPECT_EQ(actual.window_step_, parameters.window_step_);
    EXPECT_EQ(actual.impact_sum_, parameters.impact_sum_);
    EXPECT_FLOAT_EQ(actual.last_impact_sum_, parameters.last_impact_sum_);
    EXPECT_EQ(actual.accumulating_, parameters.accumulating_);
    EXPECT_EQ(actual.total_impact_, parameters.total_impact_);
    EXPECT_EQ(actual.activation_count_, parameters.activation_count_);
    EXPECT_EQ(actual.impact_sum_this_step_, parameters.impact_sum_this_step_);
    EXPECT_EQ(actual.pulse_active_, parameters.pulse_active_);
    EXPECT_FLOAT_EQ(actual.pulse_time_, parameters.pulse_time_);
    EXPECT_FLOAT_EQ(actual.amplitude_, parameters.amplitude_);
    EXPECT_EQ(actual.window_steps_, parameters.window_steps_);
    EXPECT_EQ(actual.window_stride_, parameters.window_stride_);
    EXPECT_EQ(actual.window_position_, parameters.window_position_);
    EXPECT_EQ(actual.window_check_step_, parameters.window_check_step_);
    EXPECT_FLOAT_EQ(actual.impact_multiplier_, parameters.impact_multiplier_);
    EXPECT_EQ(actual.impact_sum_max_, parameters.impact_sum_max_);
    EXPECT_EQ(actual.pulse_time_scale_, parameters.pulse_time_scale_);
    EXPECT_EQ(actual.impact_history_, parameters.impact_history_);
    EXPECT_FLOAT_EQ(actual.dt_, parameters.dt_);
    EXPECT_FLOAT_EQ(actual.pulse_duration_, parameters.pulse_duration_);
    EXPECT_FLOAT_EQ(actual.amplitude_max_, parameters.amplitude_max_);
    EXPECT_FLOAT_EQ(actual.amplitude_slope_, parameters.amplitude_slope_);
    EXPECT_FLOAT_EQ(actual.impact_midpoint_, parameters.impact_midpoint_);
    EXPECT_FLOAT_EQ(actual.rise_slope_, parameters.rise_slope_);
    EXPECT_FLOAT_EQ(actual.fall_slope_, parameters.fall_slope_);
    EXPECT_FLOAT_EQ(actual.rise_time_, parameters.rise_time_);
    EXPECT_FLOAT_EQ(actual.fall_time_scale_, parameters.fall_time_scale_);
    EXPECT_FLOAT_EQ(actual.modulation_threshold_, parameters.modulation_threshold_);
    EXPECT_FLOAT_EQ(actual.active_weight_multiplier_, parameters.active_weight_multiplier_);
    EXPECT_FLOAT_EQ(actual.min_weight_, parameters.min_weight_);
    const std::vector<float> impacts(20, 3);
    const auto expected_states = run_astrocyte(parameters, impacts.size(), impacts);
    const auto actual_states = run_astrocyte(actual, impacts.size(), impacts);
    ASSERT_EQ(actual_states.size(), expected_states.size());
    for (size_t step = 0; step < expected_states.size(); ++step)
    {
        EXPECT_FLOAT_EQ(actual_states[step].calcium_, expected_states[step].calcium_);
        EXPECT_EQ(actual_states[step].activation_count_, expected_states[step].activation_count_);
        EXPECT_EQ(actual_states[step].total_impact_, expected_states[step].total_impact_);
    }
    ASSERT_EQ(path.parent_path(), std::filesystem::current_path());
    std::filesystem::remove_all(path);
}


TEST(AstrocyteNonlinear, SignedImpactsAndWindowExpiry)
{
    Parameters parameters;
    parameters.window_steps_ = 4;
    parameters.window_stride_ = 1;
    const auto states = run_astrocyte(parameters, 5, {-2.F, 1.F, 0.F, 0.F, 0.F});
    EXPECT_FLOAT_EQ(states[3].impact_sum_, -1.F);
    EXPECT_FALSE(states[3].pulse_active_);
    EXPECT_TRUE(states[4].pulse_active_);
    EXPECT_EQ(states[4].activation_count_, 1);
    EXPECT_FLOAT_EQ(states[4].total_impact_, -1.F);
    for (float value : {-0.5F, 0.F})
    {
        const auto inactive = run_astrocyte(parameters, parameters.window_steps_, {value});
        EXPECT_FALSE(inactive.back().pulse_active_);
        EXPECT_FLOAT_EQ(inactive.back().calcium_, 0.F);
    }
}


TEST(AstrocyteNonlinear, SynapticImpactTypes)
{
    Parameters parameters;
    parameters.window_steps_ = 1;
    using OutputType = knp::synapse_traits::OutputType;
    for (auto type :
         {OutputType::EXCITATORY, OutputType::INHIBITORY_CURRENT, OutputType::INHIBITORY_CONDUCTANCE,
          OutputType::DOPAMINE, OutputType::BLOCKING})
    {
        const auto states = run_astrocyte(parameters, 1, {1.5F}, type);
        const auto &state = states.back();
        const bool inhibitory = type == OutputType::INHIBITORY_CURRENT || type == OutputType::INHIBITORY_CONDUCTANCE;
        const float expected = type == OutputType::EXCITATORY ? 1.5F : (inhibitory ? -1.5F : 0.F);
        EXPECT_FLOAT_EQ(state.total_impact_, expected);
        EXPECT_EQ(state.activation_count_, type == OutputType::EXCITATORY ? 1 : 0);
    }
    const auto negative = run_astrocyte(parameters, 1, {-1.5F});
    EXPECT_FLOAT_EQ(negative.back().total_impact_, -1.5F);
    EXPECT_EQ(negative.back().activation_count_, 0);
    const auto unknown = run_astrocyte(parameters, 1, {1.5F}, static_cast<OutputType>(-1));
    EXPECT_FLOAT_EQ(unknown.back().total_impact_, 0.F);
    EXPECT_EQ(unknown.back().activation_count_, 0);
}


TEST(AstrocyteNonlinear, InputSumRecordedBeforeReset)
{
    Parameters parameters;
    parameters.window_steps_ = 1;
    parameters.total_impact_ = 16777216.F;
    const auto states = run_astrocyte(parameters, 2, {0.25F, 1.F});
    EXPECT_EQ(states[0].activation_count_, 1);
    EXPECT_FLOAT_EQ(states[0].last_impact_sum_, 0.25F);
    EXPECT_FLOAT_EQ(states[0].total_impact_, parameters.total_impact_);
    EXPECT_TRUE(states[0].accumulating_);
    EXPECT_FLOAT_EQ(states[1].last_impact_sum_, 0.F);
    EXPECT_FALSE(states[1].accumulating_);
}
