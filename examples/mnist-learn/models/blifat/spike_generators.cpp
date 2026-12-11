/**
 * @file spike_generators.cpp
 * @brief Functions for creating specific spikes generators.
 * @kaspersky_support D. Postnikov
 * @date 05.02.2026
 * @license Apache 2.0
 * @copyright © 2026 AO Kaspersky Lab
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <knp/framework/io/periodic_spike_generator.h>

// cppcheck-suppress missingInclude
#include "global_config.h"
#include "network_functions.h"


template <>
std::function<knp::core::messaging::SpikeData(knp::core::Step)>
make_training_labels_spikes_generator<knp::neuron_traits::BLIFATNeuron>(const Dataset& dataset)
{
    return knp::framework::io::make_periodic_spike_generator(
        steps_per_image, 11,
        [&dataset](knp::core::Step image) { return dataset.get_data_for_training().first[image].first; });
}
