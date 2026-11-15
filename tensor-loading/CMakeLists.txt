include(FetchContent)
FetchContent_Declare(json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz)
FetchContent_MakeAvailable(json)

# The loader set up as a library such that gpt2 and the tests can reachit
add_library(crispy_loading)
target_sources(crispy_loading PUBLIC FILE_SET CXX_MODULES FILES loader.cpp json.cpp)
target_link_libraries(crispy_loading PUBLIC
        nlohmann_json::nlohmann_json crispy_common crispy_tensor)
target_compile_options(crispy_loading PRIVATE -Wall -Wextra)