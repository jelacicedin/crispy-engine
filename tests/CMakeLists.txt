add_executable(crispy_tests loader_test.cpp
        tensor_test.cpp)
target_link_libraries(crispy_tests PRIVATE crispy_loading GTest::gtest_main crispy_gpt2)
target_compile_definitions(crispy_tests PRIVATE
        CRISPY_DEFAULT_MODEL="${PROJECT_SOURCE_DIR}/models/gpt2/model.safetensors")
target_compile_definitions(crispy_tests PRIVATE HELLO_REFERENCE_SAFETENSORS="${PROJECT_SOURCE_DIR}/reference/gpt2_hello.safetensors")

include(GoogleTest)
gtest_discover_tests(crispy_tests)