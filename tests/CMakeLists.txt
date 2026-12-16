add_executable(crispy_tests loader_test.cpp
        reference_test.cpp
        tensor_test.cpp
        ops_test.cpp
        tokenizer_test.cpp
        generation_test.cpp)
target_link_libraries(crispy_tests PRIVATE crispy_loading GTest::gtest_main crispy_gpt2 crispy_tokenization crispy_inference)
target_compile_definitions(crispy_tests PRIVATE
        CRISPY_DEFAULT_MODEL="${PROJECT_SOURCE_DIR}/models/gpt2/model.safetensors")
target_compile_definitions(crispy_tests PRIVATE HELLO_REFERENCE_SAFETENSORS="${PROJECT_SOURCE_DIR}/reference/gpt2_hello.safetensors")
target_compile_definitions(crispy_tests PRIVATE MODEL_CONFIG_PATH="${PROJECT_SOURCE_DIR}/models/gpt2/config.json")
target_compile_definitions(crispy_tests PRIVATE VOCAB_PATH="${PROJECT_SOURCE_DIR}/models/gpt2/vocab.json")
target_compile_definitions(crispy_tests PRIVATE MERGES_PATH="${PROJECT_SOURCE_DIR}/models/gpt2/merges.txt")
target_compile_definitions(crispy_tests PRIVATE PROMPTS_PATH="${PROJECT_SOURCE_DIR}/testdata/prompts.json")
target_compile_definitions(crispy_tests PRIVATE BAD_CONFIG_FLOAT_PATH="${PROJECT_SOURCE_DIR}/testdata/bad_config_float.json")
target_compile_definitions(crispy_tests PRIVATE BAD_CONFIG_MISSING_VALUE_PATH="${PROJECT_SOURCE_DIR}/testdata/bad_config_missing_value.json")
target_compile_definitions(crispy_tests PRIVATE BAD_CONFIG_NEGATIVE_PATH="${PROJECT_SOURCE_DIR}/testdata/bad_config_neg_value.json")
target_compile_definitions(crispy_tests PRIVATE BAD_CONFIG_STRING_PATH="${PROJECT_SOURCE_DIR}/testdata/bad_config_string.json")
target_compile_definitions(crispy_tests PRIVATE BAD_CONFIG_INDIVISIBLE_PATH="${PROJECT_SOURCE_DIR}/testdata/bad_config_indivisible.json")
target_compile_definitions(crispy_tests PRIVATE GPT2_DIR="${PROJECT_SOURCE_DIR}/models/gpt2")

include(GoogleTest)
gtest_discover_tests(crispy_tests)