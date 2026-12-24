/**
 * @file neuron_astrocyte_network.cpp
 * @brief Simulation of a spiking network with two simple astrocytes and one nonlinear astrocyte.
 * @details Use --output to choose the CSV file, or --help to display command-line options.
 * Without --output, results are saved to stimulation_multi_astro_output.csv in the working directory.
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

#include <knp/core/messaging/messaging.h>
#include <knp/framework/io/output_channel.h>
#include <knp/framework/model_executor.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/program_options.hpp>

#include "network.h"
#include "observation.h"

namespace po = boost::program_options;

using knp::core::messaging::SpikeMessage;


namespace
{

/**
 * @brief Total spike counts for the neuron populations and individual neurons.
 */
struct SpikeTotals
{
    std::vector<size_t> pre_per_neuron_totals_;
    std::vector<size_t> post1_per_neuron_totals_;
    std::vector<size_t> post2_per_neuron_totals_;
    size_t pre_spike_total_ = 0;
    size_t post1_group_a_total_ = 0;
    size_t post1_group_b_total_ = 0;
    size_t post2_spike_total_ = 0;
};


/**
 * @brief Create the input spike generator for the two stimulation intervals.
 * @param pre_size number of stimulated neurons.
 * @param stim_end end of the first stimulation interval.
 * @param stim2_start start of the second stimulation interval.
 * @param stim2_end end of the second stimulation interval.
 * @param stim_interval interval between input spikes.
 * @return Input spike generator.
 */
auto make_input_generator(size_t pre_size, size_t stim_end, size_t stim2_start, size_t stim2_end, size_t stim_interval)
{
    return [pre_size, stim_end, stim2_start, stim2_end,
            stim_interval](knp::core::Step step) -> knp::core::messaging::SpikeData
    {
        knp::core::messaging::SpikeData spikes;
        if ((step < stim_end || (step >= stim2_start && step < stim2_end)) && step % stim_interval == 0)
        {
            for (size_t i = 0; i < pre_size; ++i) spikes.push_back(i);
        }
        return spikes;
    };
}


/**
 * @brief Collect network state and spikes for one simulation step.
 * @param backend backend executing the network.
 * @param output output channel containing neuron spikes.
 * @param network_description population sizes and identifiers.
 * @param step simulation step to record.
 * @param totals accumulated spike counts to update.
 * @return Recorded activity, astrocyte states and synapse weights.
 */
SimulationStep collect_simulation_step(
    knp::core::Backend &backend, knp::framework::io::output::OutputChannel &output,
    const NetworkDescription &network_description, size_t step, SpikeTotals &totals)
{
    SimulationStep result{
        step,
        0,
        0,
        0,
        0,
        read_astrocyte_state(backend, network_description.astrocyte_uids_[0]),
        read_astrocyte_state(backend, network_description.astrocyte_uids_[1]),
        read_astrocyte_state(backend, network_description.astrocyte_uids_[2]),
        read_projection_weights(backend, network_description.pre_to_post1_a_uid_),
        read_projection_weights(backend, network_description.post1_loop_b_uid_)};

    for (const auto &msg : output.read_some_from_buffer(step, step))
    {
        for (auto idx : msg.neuron_indexes_)
        {
            if (msg.header_.sender_uid_ == network_description.pre_uid_)
            {
                ++result.pre_spike_count_;
                if (idx < totals.pre_per_neuron_totals_.size()) ++totals.pre_per_neuron_totals_[idx];
            }
            else if (msg.header_.sender_uid_ == network_description.post1_uid_)
            {
                if (idx < totals.post1_per_neuron_totals_.size()) ++totals.post1_per_neuron_totals_[idx];
                if (idx == 0 || idx == 1) ++result.post1_group_a_spike_count_;
                if (idx == 2 || idx == 3) ++result.post1_group_b_spike_count_;
            }
            else if (msg.header_.sender_uid_ == network_description.post2_uid_)
            {
                ++result.post2_spike_count_;
                if (idx < totals.post2_per_neuron_totals_.size()) ++totals.post2_per_neuron_totals_[idx];
            }
        }
    }
    totals.pre_spike_total_ += result.pre_spike_count_;
    totals.post1_group_a_total_ += result.post1_group_a_spike_count_;
    totals.post1_group_b_total_ += result.post1_group_b_spike_count_;
    totals.post2_spike_total_ += result.post2_spike_count_;
    return result;
}


/**
 * @brief Explain the individual synapse weight columns in the CSV.
 */
void print_synapse_legend()
{
    // Astrocyte 1 modulates pre_to_post1_a; post1_loop_b provides unmodulated weights for comparison.
    std::cout << "\nLegend for the individual synapse columns in the CSV:" << std::endl
              << "  PreToPost1A_S0..S5 (modulated by astrocyte 1, x" << astro_weight_multipliers[0] << "): "
              << "pre0->A0, pre1->A0, pre2->A0, pre0->A1, pre1->A1, pre2->A1" << std::endl
              << "  Post1LoopB_S0..S3 (NOT modulated, weight fixed permanently): "
              << "post1(2)->post1(2), post1(3)->post1(2), post1(2)->post1(3), post1(3)->post1(3)" << std::endl;
}


/**
 * @brief Print astrocyte states and synapse weights for a recorded step.
 * @param result recorded simulation step.
 */
void print_simulation_step(const SimulationStep &result)
{
    const auto step = result.step_;
    const auto &astro1 = result.astro1_;
    const auto &astro2 = result.astro2_;
    const auto &astro3 = result.astro3_;
    const auto &pre_to_post1_a_weights = result.pre_to_post1_a_weights_;
    const auto &post1_loop_b_weights = result.post1_loop_b_weights_;

    std::cout << "Step " << step << ": A1(Ca=" << astro1.calcium_ << ",x" << astro1.multiplier_
              << ") A2(Ca=" << astro2.calcium_ << ",x" << astro2.multiplier_ << ") A3(Ca=" << astro3.calcium_ << ",x"
              << astro3.multiplier_ << ")" << std::endl;
    std::cout << "         PreToPost1A weights: [";
    for (size_t i = 0; i < pre_to_post1_a_weights.size(); ++i)
        std::cout << (i ? ", " : "") << pre_to_post1_a_weights[i];
    std::cout << "]  Post1LoopB weights: [";
    for (size_t i = 0; i < post1_loop_b_weights.size(); ++i) std::cout << (i ? ", " : "") << post1_loop_b_weights[i];
    std::cout << "]" << std::endl;
}


/**
 * @brief Print total spike counts and the output filename.
 * @param network_description neuron population sizes.
 * @param totals accumulated spike counts.
 * @param filename output CSV filename.
 */
void print_simulation_summary(
    const NetworkDescription &network_description, const SpikeTotals &totals, const std::string &filename)
{
    std::cout << "  Pre total spikes (all " << network_description.pre_size_ << " neurons): " << totals.pre_spike_total_
              << std::endl;
    for (size_t i = 0; i < network_description.pre_size_; ++i)
        std::cout << "    pre neuron " << i << ": " << totals.pre_per_neuron_totals_[i] << " spikes" << std::endl;

    std::cout << "  Post1 group A total spikes (neurons 0,1): " << totals.post1_group_a_total_ << std::endl;
    std::cout << "  Post1 group B total spikes (neurons 2,3): " << totals.post1_group_b_total_ << std::endl;
    for (size_t i = 0; i < network_description.post1_size_; ++i)
        std::cout << "    post1 neuron " << i << ": " << totals.post1_per_neuron_totals_[i] << " spikes" << std::endl;

    std::cout << "  Post2 total spikes (all " << network_description.post2_size_
              << " neurons): " << totals.post2_spike_total_ << std::endl;
    for (size_t i = 0; i < network_description.post2_size_; ++i)
        std::cout << "    post2 neuron " << i << ": " << totals.post2_per_neuron_totals_[i] << " spikes" << std::endl;

    std::cout << "  Data saved to: " << filename << std::endl;
}

}  // namespace


void run_simulation(
    const std::string &filename, const size_t total_steps = 2000, const size_t stim_end = 50,
    const size_t stim2_start = 500, const size_t stim2_end = 520, const size_t stim_interval = 10)
{
    std::cout << "\n 3 POPULATIONS + 3 ASTROCYTES " << std::endl;

    auto network_description = make_network();
    const knp::core::UID in_ch, output_uid;
    knp::framework::Model model(std::move(network_description.network_));
    model.add_input_channel(in_ch, network_description.input_uid_);
    model.add_output_channel(output_uid, network_description.pre_uid_);
    model.add_output_channel(output_uid, network_description.post1_uid_);
    model.add_output_channel(output_uid, network_description.post2_uid_);

    auto input_gen =
        make_input_generator(network_description.pre_size_, stim_end, stim2_start, stim2_end, stim_interval);
    knp::framework::BackendLoader backend_loader;

    SpikeTotals totals{
        std::vector<size_t>(network_description.pre_size_, 0), std::vector<size_t>(network_description.post1_size_, 0),
        std::vector<size_t>(network_description.post2_size_, 0)};
    size_t step_counter = 0;
    std::vector<SimulationStep> results;
    results.reserve(total_steps);

    knp::framework::ModelExecutor model_executor(
        model, backend_loader.load_by_name("knp-cpu-single-threaded-backend"), {{in_ch, input_gen}});
    auto backend = model_executor.get_backend();
    auto &output = model_executor.get_loader().get_output_channel(output_uid);

    print_synapse_legend();
    std::ofstream data_file(filename);
    if (!data_file)
    {
        throw std::runtime_error("Could not open output CSV file: " + filename);
    }
    // Output channels are updated before this observer runs.
    model_executor.add_observer<SpikeMessage>(
        [&](const std::vector<SpikeMessage> &)
        {
            const size_t step = step_counter++;
            auto result = collect_simulation_step(*backend, output, network_description, step, totals);
            if (step % 100 == 0) print_simulation_step(result);
            results.push_back(std::move(result));
        },
        {network_description.astrocyte_uids_[2]});

    model_executor.start([total_steps](knp::core::Step step) { return step < total_steps; });
    write_simulation_results(data_file, results);
    print_simulation_summary(network_description, totals, filename);
}


int main(int argc, char **argv)
{
    try
    {
        po::options_description options("Options");
        options.add_options()("help,h", "Produce help message.")(
            "output,o", po::value<std::string>()->default_value("stimulation_multi_astro_output.csv"),
            "Output CSV file.");
        po::variables_map options_map;
        po::store(po::parse_command_line(argc, argv, options), options_map);
        po::notify(options_map);
        if (options_map.count("help"))
        {
            std::cout << options << std::endl;
            return EXIT_SUCCESS;
        }

        std::cout << "==========================" << std::endl;
        std::cout << "   3 POPULATIONS + 3 INDEPENDENT ASTROCYTES" << std::endl;
        std::cout << "   - Astro1 (Simple): monitors and modulates pre->post1[0,1] and its recurrent loop" << std::endl;
        std::cout << "   - Astro2 (Simple): monitors and modulates pre->post1[2,3] (input)" << std::endl;
        std::cout << "   - Astro3 (Nonlinear): monitors and modulates pre->post2 and post2's recurrent loop"
                  << std::endl;
        std::cout << "==========================\n" << std::endl;

        run_simulation(options_map["output"].as<std::string>());

        return EXIT_SUCCESS;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
}
