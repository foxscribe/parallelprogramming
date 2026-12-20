add_executable(lw3
        main.cpp
        Bank.cpp
        Bank.h
        Wallet.cpp
        Wallet.h
        Participant.cpp
        Participant.h
        Simulation.cpp
        Simulation.h)

add_executable(lw3_tests Bank.cpp Bank.h tests.cpp)
target_link_libraries(lw3_tests PRIVATE Catch2::Catch2WithMain)
catch_discover_tests(lw3_tests)