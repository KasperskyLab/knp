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


void run_simulation(
    const std::string &filename, const size_t total_steps = 2000, const size_t stim_end = 50,
    const size_t stim2_start = 500, const size_t stim2_end = 520, const size_t stim_interval = 10)
{
    std::cout << "\n 3 POPULATIONS + 3 ASTROCYTES \n";

    auto network_description = make_network();
    const auto pre_uid = network_description.pre_uid_;
    const auto post1_uid = network_description.post1_uid_;
    const auto post2_uid = network_description.post2_uid_;
    const auto input_uid = network_description.input_uid_;
    const auto astro1_uid = network_description.astrocyte_uids_[0];
    const auto astro2_uid = network_description.astrocyte_uids_[1];
    const auto astro3_uid = network_description.astrocyte_uids_[2];
    const auto pre_to_post1_a_uid = network_description.pre_to_post1_a_uid_;
    const auto post1_loop_b_uid = network_description.post1_loop_b_uid_;

    const knp::core::UID in_ch, output_uid;
    knp::framework::Model model(std::move(network_description.network_));
    model.add_input_channel(in_ch, input_uid);
    model.add_output_channel(output_uid, pre_uid);
    model.add_output_channel(output_uid, post1_uid);
    model.add_output_channel(output_uid, post2_uid);

    auto input_gen = [stim_end, stim2_start, stim2_end,
                      stim_interval](knp::core::Step step) -> knp::core::messaging::SpikeData
    {
        knp::core::messaging::SpikeData spikes;
        if ((step < stim_end || (step >= stim2_start && step < stim2_end)) && step % stim_interval == 0)
        {
            for (size_t i = 0; i < pre_size; ++i) spikes.push_back(i);
        }
        return spikes;
    };

    knp::framework::BackendLoader backend_loader;

    size_t pre_spike_total = 0;
    std::vector<size_t> pre_per_neuron_totals(pre_size, 0);
    size_t post1_group_a_total = 0;
    size_t post1_group_b_total = 0;
    std::vector<size_t> post1_per_neuron_totals(post1_size, 0);
    size_t post2_spike_total = 0;
    std::vector<size_t> post2_per_neuron_totals(post2_size, 0);
    size_t step_counter = 0;
    std::vector<SimulationStep> results;
    results.reserve(total_steps);

    knp::framework::ModelExecutor model_executor(
        model, backend_loader.load_by_name("knp-cpu-single-threaded-backend"), {{in_ch, input_gen}});
    auto backend = model_executor.get_backend();
    auto &output = model_executor.get_loader().get_output_channel(output_uid);

    // Astrocyte 1 modulates pre_to_post1_a; post1_loop_b provides unmodulated weights for comparison.
    std::cout << "\nLegend for the individual synapse columns in the CSV:\n";
    std::cout << "  PreToPost1A_S0..S5 (modulated by astrocyte 1, x" << astro_weight_multipliers[0] << "): "
              << "pre0->A0, pre1->A0, pre2->A0, pre0->A1, pre1->A1, pre2->A1\n";
    std::cout << "  Post1LoopB_S0..S3 (NOT modulated, weight fixed permanently): "
              << "post1(2)->post1(2), post1(3)->post1(2), post1(2)->post1(3), post1(3)->post1(3)\n";

    std::ofstream data_file(filename);
    if (!data_file)
    {
        throw std::runtime_error("Could not open output CSV file: " + filename);
    }
    model_executor.add_observer<SpikeMessage>(
        [backend, astro1_uid, astro2_uid, astro3_uid, pre_to_post1_a_uid, post1_loop_b_uid, &step_counter, &results,
         pre_uid, post1_uid, post2_uid, &output, &pre_spike_total, &pre_per_neuron_totals, &post1_group_a_total,
         &post1_group_b_total, &post1_per_neuron_totals, &post2_spike_total,
         &post2_per_neuron_totals](const std::vector<SpikeMessage> &)
        {
            const size_t step = step_counter++;
            SimulationStep result{
                step,
                0,
                0,
                0,
                0,
                read_astrocyte_state(*backend, astro1_uid),
                read_astrocyte_state(*backend, astro2_uid),
                read_astrocyte_state(*backend, astro3_uid),
                read_projection_weights(*backend, pre_to_post1_a_uid),
                read_projection_weights(*backend, post1_loop_b_uid)};

            for (const auto &msg : output.read_some_from_buffer(step, step))
            {
                for (auto idx : msg.neuron_indexes_)
                {
                    if (msg.header_.sender_uid_ == pre_uid)
                    {
                        ++result.pre_spike_count_;
                        if (idx < pre_per_neuron_totals.size()) ++pre_per_neuron_totals[idx];
                    }
                    else if (msg.header_.sender_uid_ == post1_uid)
                    {
                        if (idx < post1_per_neuron_totals.size()) ++post1_per_neuron_totals[idx];
                        if (idx == 0 || idx == 1) ++result.post1_group_a_spike_count_;
                        if (idx == 2 || idx == 3) ++result.post1_group_b_spike_count_;
                    }
                    else if (msg.header_.sender_uid_ == post2_uid)
                    {
                        ++result.post2_spike_count_;
                        if (idx < post2_per_neuron_totals.size()) ++post2_per_neuron_totals[idx];
                    }
                }
            }
            pre_spike_total += result.pre_spike_count_;
            post1_group_a_total += result.post1_group_a_spike_count_;
            post1_group_b_total += result.post1_group_b_spike_count_;
            post2_spike_total += result.post2_spike_count_;

            const auto &astro1 = result.astro1_;
            const auto &astro2 = result.astro2_;
            const auto &astro3 = result.astro3_;
            const auto &pre_to_post1_a_weights = result.pre_to_post1_a_weights_;
            const auto &post1_loop_b_weights = result.post1_loop_b_weights_;
            if (step % 100 == 0)
            {
                std::cout << "Step " << step << ": A1(Ca=" << astro1.calcium_ << ",x" << astro1.multiplier_
                          << ") A2(Ca=" << astro2.calcium_ << ",x" << astro2.multiplier_
                          << ") A3(Ca=" << astro3.calcium_ << ",x" << astro3.multiplier_ << ")\n";
                std::cout << "         PreToPost1A weights: [";
                for (size_t i = 0; i < pre_to_post1_a_weights.size(); ++i)
                    std::cout << (i ? ", " : "") << pre_to_post1_a_weights[i];
                std::cout << "]  Post1LoopB weights: [";
                for (size_t i = 0; i < post1_loop_b_weights.size(); ++i)
                    std::cout << (i ? ", " : "") << post1_loop_b_weights[i];
                std::cout << "]\n";
            }
            results.push_back(std::move(result));
        },
        {astro3_uid});

    model_executor.start([total_steps](knp::core::Step step) { return step < total_steps; });
    write_simulation_results(data_file, results);

    std::cout << "  Pre total spikes (all " << pre_size << " neurons): " << pre_spike_total << std::endl;
    for (size_t i = 0; i < pre_size; ++i)
        std::cout << "    pre neuron " << i << ": " << pre_per_neuron_totals[i] << " spikes\n";

    std::cout << "  Post1 group A total spikes (neurons 0,1): " << post1_group_a_total << "\n";
    std::cout << "  Post1 group B total spikes (neurons 2,3): " << post1_group_b_total << "\n";
    for (size_t i = 0; i < post1_size; ++i)
        std::cout << "    post1 neuron " << i << ": " << post1_per_neuron_totals[i] << " spikes\n";

    std::cout << "  Post2 total spikes (all " << post2_size << " neurons): " << post2_spike_total << "\n";
    for (size_t i = 0; i < post2_size; ++i)
        std::cout << "    post2 neuron " << i << ": " << post2_per_neuron_totals[i] << " spikes\n";

    std::cout << "  Data saved to: " << filename << "\n";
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

        std::cout << "==========================\n";
        std::cout << "   3 POPULATIONS + 3 INDEPENDENT ASTROCYTES\n";
        std::cout << "   - Astro1 (Simple): monitors and modulates pre->post1[0,1] and its recurrent loop\n";
        std::cout << "   - Astro2 (Simple): monitors and modulates pre->post1[2,3] (input)\n";
        std::cout << "   - Astro3 (Nonlinear): monitors and modulates pre->post2 and post2's recurrent loop\n";
        std::cout << "==========================\n\n";

        run_simulation(options_map["output"].as<std::string>());

        return EXIT_SUCCESS;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
}
