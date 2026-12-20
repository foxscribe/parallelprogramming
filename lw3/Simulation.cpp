#include "Simulation.h"

#include <chrono>
#include <functional>
#include <iostream>
#include <thread>

extern std::atomic<bool> g_stopRequested;

namespace {
    constexpr Money INITIAL_MONEY = 100000;
    constexpr Money SALARY = 40;
    constexpr Money ELECTRICITY_COST = 10;
    constexpr Money ALLOWANCE = 10;
    constexpr Money PRODUCT_PRICE = 10;

    class Actor : public Participant {
    public:
        using Action = std::function<void()>;

        Actor(std::string name, Bank &bank, const AccountId account, const Money initialCash = 0)
            : Participant(std::move(name), bank, account, initialCash) {
        }

        void SetAction(Action action) {
            m_action = std::move(action);
        }

        void TakeTurn() override {
            if (!g_stopRequested.load(std::memory_order_relaxed))
                m_action();
        }

    private:
        Action m_action;
    };
}


Simulation::Simulation(const bool quiet)
    : m_bank(INITIAL_MONEY),
      m_quiet(quiet) {
    m_directorAccount = m_bank.OpenAccount();
    m_fatherAccount = m_bank.OpenAccount();
    m_sellerAccount = m_bank.OpenAccount();
    m_factoryAccount = m_bank.OpenAccount();

    m_bank.DepositMoney(m_directorAccount, 10000);
    m_bank.DepositMoney(m_fatherAccount, 10000);
    m_bank.DepositMoney(m_sellerAccount, 10000);
    m_bank.DepositMoney(m_factoryAccount, 60000);

    m_director = std::make_unique<Actor>(
        "Director", m_bank, m_directorAccount, 1000);

    m_father = std::make_unique<Actor>(
        "Father", m_bank, m_fatherAccount, 1000);

    m_mother = std::make_unique<Actor>(
        "Mother", m_bank, m_fatherAccount, 1000);

    m_son = std::make_unique<Actor>(
        "Son", m_bank, m_fatherAccount, 1000);

    m_daughter = std::make_unique<Actor>(
        "Daughter", m_bank, m_fatherAccount, 1000);

    m_seller = std::make_unique<Actor>(
        "Seller", m_bank, m_sellerAccount, 5000);

    m_participants = {
        m_director.get(),
        m_father.get(),
        m_mother.get(),
        m_son.get(),
        m_daughter.get(),
        m_seller.get()
    };

    auto &director = dynamic_cast<Actor &>(*m_director);
    auto &father = dynamic_cast<Actor &>(*m_father);
    auto &mother = dynamic_cast<Actor &>(*m_mother);
    auto &son = dynamic_cast<Actor &>(*m_son);
    auto &daughter = dynamic_cast<Actor &>(*m_daughter);
    auto &seller = dynamic_cast<Actor &>(*m_seller);

    director.SetAction([this, &director, &father] {
        if (!m_bank.TryWithdrawMoney(m_factoryAccount, SALARY))
            return;

        m_bank.DepositMoney(father.GetAccount(), SALARY);

        Log(director.GetName() + " paid salary to " + father.GetName() + ": " +
            std::to_string(SALARY));
    });

    father.SetAction([this, &father, &mother, &son, &daughter] {
        // Получение зарплаты.
        if (m_bank.TryWithdrawMoney(father.GetAccount(), SALARY)) {
            father.GetWallet().Receive(SALARY);

            Log(father.GetName() + " received salary: " +
                std::to_string(SALARY));
        }

        // Оплата электричества.
        if (father.GetWallet().TryTake(ELECTRICITY_COST)) {
            m_bank.DepositMoney(m_factoryAccount, ELECTRICITY_COST);

            Log(father.GetName() + " paid for electricity: " +
                std::to_string(ELECTRICITY_COST));
        }

        // Карманные деньги членам семьи.
        father.GetWallet().TransferTo(
            mother.GetWallet(), ALLOWANCE);

        father.GetWallet().TransferTo(
            son.GetWallet(), ALLOWANCE);

        father.GetWallet().TransferTo(
            daughter.GetWallet(), ALLOWANCE);
    });

    mother.SetAction([this, &mother, &seller] {
        if (mother.GetWallet().TransferTo(
            seller.GetWallet(), PRODUCT_PRICE)) {
            Log(mother.GetName() + " bought goods: " +
                std::to_string(PRODUCT_PRICE));
        }
    });

    son.SetAction([this, &son, &seller] {
        if (son.GetWallet().TransferTo(
            seller.GetWallet(), PRODUCT_PRICE)) {
            Log(son.GetName() + " bought goods: " +
                std::to_string(PRODUCT_PRICE));
        }
    });

    daughter.SetAction([this, &daughter, &seller] {
        if (daughter.GetWallet().TransferTo(
            seller.GetWallet(), PRODUCT_PRICE)) {
            Log(daughter.GetName() + " bought goods: " +
                std::to_string(PRODUCT_PRICE));
        }
    });

    seller.SetAction([this, &seller] {
        // Внесение выручки в банк.
        if (seller.GetWallet().TryTake(PRODUCT_PRICE)) {
            m_bank.DepositMoney(
                seller.GetAccount(), PRODUCT_PRICE);

            Log(seller.GetName() + " deposited income: " +
                std::to_string(PRODUCT_PRICE));
        }

        // Оплата электричества.
        if (m_bank.TryWithdrawMoney(
            seller.GetAccount(), ELECTRICITY_COST)) {
            m_bank.DepositMoney(m_factoryAccount, ELECTRICITY_COST);

            Log(seller.GetName() + " paid for electricity " + std::to_string(ELECTRICITY_COST));
        }
    });
}


void Simulation::Log(const std::string &message) const {
    if (!m_quiet) {
        static std::mutex outputMutex;
        std::lock_guard lock(outputMutex);
        std::cout << message << '\n';
    }
}

void Simulation::RunSingle() {
    while (!g_stopRequested.load(std::memory_order_relaxed)) {
        for (auto *participant: m_participants) {
            if (g_stopRequested.load(std::memory_order_relaxed))
                break;

            participant->TakeTurn();
        }
    }
}

void Simulation::RunParallel() {
    std::vector<std::jthread> threads;

    for (auto *participant: m_participants) {
        threads.emplace_back([participant] {
            while (!g_stopRequested.load(std::memory_order_relaxed)) {
                participant->TakeTurn();
                std::this_thread::yield();
            }
        });
    }
}

Money Simulation::GetTotalWalletCash() const {
    Money total = 0;

    for (const auto *participant: m_participants)
        total += participant->GetWalletBalance();

    return total;
}

Money Simulation::GetTotalAccountBalance() const {
    Money total = 0;

    total += m_bank.GetAccountBalance(m_directorAccount);
    total += m_bank.GetAccountBalance(m_fatherAccount);
    total += m_bank.GetAccountBalance(m_sellerAccount);
    total += m_bank.GetAccountBalance(m_factoryAccount);

    return total;
}

void Simulation::PrintResults(const double elapsed) const {
    const Money walletCash = GetTotalWalletCash();
    const Money bankCash = m_bank.GetCash();
    const Money accountBalance = GetTotalAccountBalance();
    const auto operations = m_bank.GetOperationsCount();

    std::cout << "\n========== RESULTS ==========\n";

    std::cout << "Cash in wallets: "
            << walletCash << '\n';

    std::cout << "Cash in the bank: "
            << bankCash << '\n';

    std::cout << "Money on accounts: "
            << accountBalance << '\n';

    std::cout << "Total money: "
            << bankCash + accountBalance << '\n';

    std::cout << "Bank operations: "
            << operations << '\n';

    std::cout << "Operations per second: " << static_cast<long>(static_cast<double>(operations) / elapsed) << '\n';

    std::cout << "Cash check: "
            << (walletCash == bankCash ? "OK" : "FAILED")
            << '\n';

    std::cout << "Money conservation check: "
            << (bankCash + accountBalance == INITIAL_MONEY
                    ? "OK"
                    : "FAILED")
            << '\n';
}
