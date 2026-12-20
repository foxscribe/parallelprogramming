#include <catch2/catch_test_macros.hpp>

#include "Bank.h"

#include <thread>
#include <vector>

TEST_CASE (

"Bank initialization"
)
{
    const Bank bank(1000);

    REQUIRE(bank.GetCash() == 1000);

    REQUIRE_THROWS_AS(Bank(-1), std::out_of_range);
}

TEST_CASE (

"Opening accounts"
)
{
    Bank bank(1000);

    const auto first = bank.OpenAccount();
    const auto second = bank.OpenAccount();

    REQUIRE(first != second);
    REQUIRE(bank.GetAccountBalance(first) == 0);
    REQUIRE(bank.GetAccountBalance(second) == 0);
}

TEST_CASE (

"Closing accounts"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    bank.DepositMoney(account, 300);

    REQUIRE(bank.CloseAccount(account) == 300);
    REQUIRE(bank.GetCash() == 1000);

    REQUIRE_THROWS_AS(
        bank.GetAccountBalance(account),
        BankOperationError
    );

    REQUIRE_THROWS_AS(
        bank.CloseAccount(account),
        BankOperationError
    );
}

TEST_CASE (

"Depositing money"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    bank.DepositMoney(account, 300);

    REQUIRE(bank.GetAccountBalance(account) == 300);
    REQUIRE(bank.GetCash() == 700);
}

TEST_CASE (

"Withdrawing money"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    bank.DepositMoney(account, 300);
    bank.WithdrawMoney(account, 100);

    REQUIRE(bank.GetAccountBalance(account) == 200);
    REQUIRE(bank.GetCash() == 800);
}

TEST_CASE (

"TryWithdrawMoney"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    bank.DepositMoney(account, 100);

    REQUIRE(bank.TryWithdrawMoney(account, 50));
    REQUIRE(bank.GetAccountBalance(account) == 50);

    REQUIRE_FALSE(bank.TryWithdrawMoney(account, 100));

    REQUIRE(bank.GetAccountBalance(account) == 50);
    REQUIRE(bank.GetCash() == 950);
}

TEST_CASE (

"Negative amounts"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    SECTION("Negative deposit")
    {
        REQUIRE_THROWS_AS(
            bank.DepositMoney(account, -10),
            std::out_of_range
        );
    }

    SECTION("Negative withdrawal")
    {
        REQUIRE_THROWS_AS(
            bank.WithdrawMoney(account, -10),
            std::out_of_range
        );
    }

    SECTION("Negative TryWithdrawMoney")
    {
        REQUIRE_THROWS_AS(
            bank.TryWithdrawMoney(account, -10),
            std::out_of_range
        );
    }

    REQUIRE(bank.GetAccountBalance(account) == 0);
    REQUIRE(bank.GetCash() == 1000);
}

TEST_CASE (

"Insufficient cash"
)
{
    Bank bank(100);

    const auto account = bank.OpenAccount();

    REQUIRE_THROWS_AS(
        bank.DepositMoney(account, 200),
        BankOperationError
    );

    REQUIRE(bank.GetAccountBalance(account) == 0);
    REQUIRE(bank.GetCash() == 100);
}

TEST_CASE (

"Insufficient account balance"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    REQUIRE_THROWS_AS(
        bank.WithdrawMoney(account, 100),
        BankOperationError
    );

    REQUIRE(bank.GetAccountBalance(account) == 0);
    REQUIRE(bank.GetCash() == 1000);
}

TEST_CASE (

"Nonexistent account"
)
{
    Bank bank(1000);

    REQUIRE_THROWS_AS(
        bank.DepositMoney(999, 10),
        BankOperationError
    );

    REQUIRE_THROWS_AS(
        bank.WithdrawMoney(999, 10),
        BankOperationError
    );

    REQUIRE_THROWS_AS(
        bank.TryWithdrawMoney(999, 10),
        BankOperationError
    );

    REQUIRE_THROWS_AS(
        bank.GetAccountBalance(999),
        BankOperationError
    );

    REQUIRE_THROWS_AS(
        bank.CloseAccount(999),
        BankOperationError
    );

    REQUIRE(bank.GetCash() == 1000);
}

TEST_CASE (

"Failed operations do not modify money"
)
{
    Bank bank(1000);

    const auto account = bank.OpenAccount();

    bank.DepositMoney(account, 500);

    const Money initialCash = bank.GetCash();
    const Money initialBalance = bank.GetAccountBalance(account);

    REQUIRE_THROWS(bank.WithdrawMoney(account, 600));
    REQUIRE_THROWS(bank.DepositMoney(account, 600));
    REQUIRE_THROWS(bank.DepositMoney(account, -1));

    REQUIRE(bank.GetCash() == initialCash);
    REQUIRE(bank.GetAccountBalance(account) == initialBalance);
}

TEST_CASE (

"Operation counter"
)
{
    Bank bank(1000);

    REQUIRE(bank.GetOperationsCount() == 0);

    const auto account = bank.OpenAccount();

    REQUIRE(bank.GetOperationsCount() == 1);

    bank.DepositMoney(account, 100);
    REQUIRE(bank.GetOperationsCount() == 2);

    bank.WithdrawMoney(account, 50);
    REQUIRE(bank.GetOperationsCount() == 3);

    REQUIRE(bank.TryWithdrawMoney(account, 100) == false);
    REQUIRE(bank.GetOperationsCount() == 4);

    REQUIRE(bank.GetAccountBalance(account) == 50);
    REQUIRE(bank.GetOperationsCount() == 5);

    REQUIRE(bank.GetCash() == 950);
    REQUIRE(bank.GetOperationsCount() == 6);

    REQUIRE(bank.GetOperationsCount() == 6);
}

TEST_CASE (

"Multithreaded bank operations"
)
{
    constexpr int THREAD_COUNT = 8;
    constexpr int ITERATIONS = 100000;

    Bank bank(1000000);

    const auto account = bank.OpenAccount();

    const Money initialCash = bank.GetCash();
    const Money initialBalance = bank.GetAccountBalance(account);

    const auto initialOperations = bank.GetOperationsCount();

    std::vector<std::jthread> threads;

    for (int i = 0; i < THREAD_COUNT; ++i)
    {
        threads.emplace_back([&]
        {
            for (int j = 0; j < ITERATIONS; ++j)
            {
                bank.DepositMoney(account, 1);
                bank.WithdrawMoney(account, 1);
            }
        });
    }

    for (auto& thread : threads)
        thread.join();

    REQUIRE(
        bank.GetOperationsCount() - initialOperations ==
        THREAD_COUNT * ITERATIONS * 2
    );

    REQUIRE(bank.GetCash() == initialCash);
    REQUIRE(bank.GetAccountBalance(account) == initialBalance);
}