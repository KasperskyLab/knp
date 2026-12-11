/**
 * @file messaging_test.cpp.
 * @brief Testing of message functions.
 * @kaspersky_support A. Vartenkov
 * @date 19.04.2023.
 * @license Apache 2.0
 * @copyright © 2024-2025 AO Kaspersky Lab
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

#include <flatbuffers/flatbuffers.h>
#include <knp/core/messaging/message_envelope.h>
#include <knp/core/messaging/messaging.h>
#include <knp/core/subscription.h>

#include <tests_common.h>

#include <sstream>
#include <stdexcept>


namespace knp::tesing
{

TEST(MessageSuite, SpikeToChannelTest)
{
    const knp::core::UID uid(true);
    const size_t time = 7;
    const knp::core::messaging::SpikeData indices = {1, 2, 3, 4, 5};

    knp::core::messaging::SpikeMessage message_in{{uid, time}, indices};
    knp::core::messaging::SpikeMessage message_out;
    std::stringstream stream;

    stream << message_in;
    stream >> message_out;

    ASSERT_EQ(uid, message_out.header_.sender_uid_);
    ASSERT_EQ(message_out.header_.send_time_, 7);
    ASSERT_EQ(message_out.neuron_indexes_, indices);
}


TEST(MessageSuite, ImpactToChannelTest)  // cppcheck-suppress syntaxError
{
    const knp::core::UID uid{true}, pre_uid{true}, post_uid{true};
    const size_t time = 7;
    const bool forcing = true;
    const knp::synapse_traits::OutputType type = knp::synapse_traits::OutputType::DOPAMINE;
    const std::vector<knp::core::messaging::SynapticImpact> impacts{{1, 2, type, 3, 4}, {5, 6, type, 7, 8}};

    const knp::core::messaging::SynapticImpactMessage message_in{{uid, time}, pre_uid, post_uid, forcing, impacts};
    knp::core::messaging::SynapticImpactMessage message_out;

    std::stringstream stream;

    stream << message_in;
    stream >> message_out;

    ASSERT_EQ(message_out.header_.sender_uid_, uid);
    ASSERT_EQ(message_out.header_.send_time_, time);
    ASSERT_EQ(message_out.presynaptic_population_uid_, pre_uid);
    ASSERT_EQ(message_out.postsynaptic_population_uid_, post_uid);
    ASSERT_EQ(message_out.is_forcing_, forcing);
    ASSERT_EQ(message_out.impacts_, impacts);
}


TEST(MessageSuite, SubscriptionTest)
{
    const knp::core::UID s_uid;
    knp::core::Subscription<knp::core::messaging::SpikeMessage> subs{s_uid, {knp::core::UID()}};

    ASSERT_EQ(subs.get_receiver_uid(), s_uid);

    subs.add_message(knp::core::messaging::SpikeMessage());
    ASSERT_EQ(subs.get_messages().size(), 1);
}


TEST(MessageSuite, SpikeMessageWithImpossibleIndexCountTest)
{
    const knp::core::messaging::MessageHeader header{knp::core::UID{}, 0};
    std::stringstream stream;
    stream << header << " 18446744073709551615";

    knp::core::messaging::SpikeMessage msg;
    ASSERT_THROW(stream >> msg, std::runtime_error);
}


TEST(MessageSuite, SpikeMessageWithFewerIndexesThanDeclaredTest)
{
    const knp::core::messaging::MessageHeader header{knp::core::UID{}, 0};
    std::stringstream stream;
    stream << header << " 3 1 2";

    knp::core::messaging::SpikeMessage msg;
    ASSERT_THROW(stream >> msg, std::runtime_error);
}


TEST(MessageSuite, SynapticImpactMessageWithImpossibleImpactCountTest)
{
    const knp::core::messaging::MessageHeader header{knp::core::UID{}, 0};
    std::stringstream stream;
    stream << header << " " << knp::core::UID{} << " " << knp::core::UID{} << " 0 18446744073709551615";

    knp::core::messaging::SynapticImpactMessage msg;
    ASSERT_THROW(stream >> msg, std::runtime_error);
}


TEST(MessageSuite, HeaderIOTest)
{
    std::stringstream stream;
    const knp::core::UID uid;
    const uint64_t time = 12345;
    const knp::core::messaging::MessageHeader header_in{uid, time};
    knp::core::messaging::MessageHeader header_out;

    stream << header_in;
    stream >> header_out;
    ASSERT_EQ(header_in.sender_uid_, header_out.sender_uid_);
    ASSERT_EQ(header_in.send_time_, header_out.send_time_);
}

namespace
{
// Build an envelope that holds an empty table of the given message type (1 - spike, 2 - synaptic impact).
// Every field of the message table is optional in the schema, so such a buffer passes FlatBuffers verification.
std::vector<uint8_t> make_envelope_with_empty_message(uint8_t message_type)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto start = builder.StartTable();
    const auto message = flatbuffers::Offset<void>(builder.EndTable(start));

    const auto envelope_start = builder.StartTable();
    builder.AddElement<uint8_t>(4, message_type, 0);
    builder.AddOffset(6, message);
    const auto envelope = flatbuffers::Offset<void>(builder.EndTable(envelope_start));
    builder.Finish(envelope);
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}
}  // namespace


TEST(MessageSuite, EnvelopeWithoutSpikeMessageFieldsTest)
{
    const auto buffer = make_envelope_with_empty_message(1);
    ASSERT_THROW(knp::core::messaging::extract_from_envelope(buffer), std::runtime_error);
}


TEST(MessageSuite, EnvelopeWithoutSynapticImpactMessageFieldsTest)
{
    const auto buffer = make_envelope_with_empty_message(2);
    ASSERT_THROW(knp::core::messaging::extract_from_envelope(buffer), std::runtime_error);
}


}  // namespace knp::tesing
